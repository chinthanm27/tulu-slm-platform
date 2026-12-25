"""Tulu typed in English letters ("encha ullar") -> Kannada script ("ಎಂಚ ಉಲ್ಲರ್").

Casual spelling is ambiguous (d = ದ or ಡ, l = ಲ or ಳ, e = ಎ or ಏ ...), so every word is spelled
in all the ways it could be read, and a letter-sequence model of Tulu (models/tulu_chars.json:
how often each letter follows the 3 before it, counted over Tulu words; no sentences) picks the
most Tulu-like spelling.
The same rules are in web/engine.js (romanToKannada) for the website: keep them in step.
"""
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

CHARLM_PATH = Path(__file__).resolve().parent / "models" / "tulu_chars.json"
ORDER = 4

# consonants: longest first; each maps to the possible Kannada letters, most likely first
CONS = [
    ("ksh", ["ಕ್ಷ"]), ("chh", ["ಛ"]), ("ch", ["ಚ"]), ("kh", ["ಖ"]), ("gh", ["ಘ"]), ("jh", ["ಝ"]),
    ("th", ["ತ", "ಥ"]), ("dh", ["ದ", "ಧ"]), ("ph", ["ಫ"]), ("bh", ["ಭ"]), ("sh", ["ಶ", "ಷ"]),
    ("ng", ["ಂಗ", "ಙ"]), ("k", ["ಕ"]), ("c", ["ಕ"]), ("q", ["ಕ"]), ("g", ["ಗ"]), ("j", ["ಜ"]), ("z", ["ಜ"]),
    ("t", ["ತ", "ಟ"]), ("d", ["ದ", "ಡ"]), ("n", ["ನ", "ಣ"]), ("p", ["ಪ"]), ("f", ["ಫ"]), ("b", ["ಬ"]),
    ("m", ["ಮ"]), ("y", ["ಯ"]), ("r", ["ರ"]), ("l", ["ಲ", "ಳ"]), ("v", ["ವ"]), ("w", ["ವ"]),
    ("s", ["ಸ"]), ("h", ["ಹ"]), ("x", ["ಕ್ಸ"]),
]
# vowels: (independent letters, vowel signs after a consonant)
VOW = [
    ("aa", ["ಆ"], ["ಾ"]), ("ai", ["ಐ"], ["ೈ"]), ("au", ["ಔ"], ["ೌ"]), ("ee", ["ಈ", "ಏ"], ["ೀ", "ೇ"]),
    ("ii", ["ಈ"], ["ೀ"]), ("oo", ["ಊ", "ಓ"], ["ೂ", "ೋ"]), ("uu", ["ಊ"], ["ೂ"]), ("ou", ["ಔ"], ["ೌ"]),
    ("a", ["ಅ", "ಆ"], ["", "ಾ"]), ("i", ["ಇ", "ಈ"], ["ಿ", "ೀ"]), ("u", ["ಉ", "ಊ"], ["ು", "ೂ"]),
    ("e", ["ಎ", "ಏ"], ["ೆ", "ೇ"]), ("o", ["ಒ", "ಓ"], ["ೊ", "ೋ"]),
]
VIRAMA = "್"
MAX_CANDIDATES = 512
ENGLISH_SHORT = {"hi", "hey", "hello", "ok", "okay", "yes", "no", "bye", "a", "i"}
_WORD = re.compile(r"[A-Za-z]+")


def _units(word):
    """'encha' -> [('V','e'), ('C','n'), ('C','ch'), ('V','a')]"""
    w, out, i = word.lower(), [], 0
    while i < len(w):
        for key, *_ in VOW:
            if w.startswith(key, i):
                out.append(("V", key)); i += len(key); break
        else:
            for key, _ in CONS:
                if w.startswith(key, i):
                    out.append(("C", key)); i += len(key); break
            else:
                i += 1
    return out


def spellings(word, short_vowels=False):
    """Every Kannada-script reading of one Latin word, most likely first.
    short_vowels: a single a / i / u is always short (how names are usually typed)."""
    units = _units(word)
    cons, vow = dict(CONS), {k: (ind, sig) for k, ind, sig in VOW}
    choices = []
    for j, (kind, key) in enumerate(units):
        prev = units[j - 1][0] if j else None
        nxt = units[j + 1][0] if j + 1 < len(units) else None
        if kind == "V":
            ind, sig = vow[key]
            opts = sig if prev == "C" else ind
            choices.append(opts[:1] if short_vowels and key in ("a", "i", "u") else opts)
        else:
            opts = cons[key]
            if nxt != "V":                      # no vowel after it: dead consonant (ಲ್)
                opts = [o + VIRAMA for o in opts]
                if key in ("n", "m") and nxt == "C":
                    opts = opts + ["ಂ"]          # n/m before a consonant is usually the anusvara (ಎಂಚ)
            choices.append(opts)
    out = []
    for combo in itertools.product(*choices):
        out.append("".join(combo))
        if len(out) >= MAX_CANDIDATES:
            break
    return out


def build_charlm(words, min_count=2):
    """words: Kannada-script Tulu words -> {context: {next letter: count}} (contexts of 0-3 letters)."""
    counts = Counter()
    for w, n in Counter(words).items():
        s = "^" * (ORDER - 1) + w + "$"
        for i in range(ORDER - 1, len(s)):
            for k in range(ORDER):
                counts[(s[i - k:i], s[i])] += n
    lm = {}
    for (ctx, c), n in counts.items():
        if n >= min_count:
            lm.setdefault(ctx, {})[c] = n
    return lm


# Kannada script -> casual English letters, to learn how Tulu looks when typed in English letters
_KN_LATIN = {**dict(zip("ಅಆಇಈಉಊಋಎಏಐಒಓಔ", ["a", "aa", "i", "ee", "u", "oo", "ru", "e", "e", "ai", "o", "o", "au"])),
             **dict(zip("ಾಿೀುೂೃೆೇೈೊೋೌ", ["aa", "i", "ee", "u", "oo", "ru", "e", "e", "ai", "o", "o", "au"])),
             **dict(zip("ಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಲವಶಷಸಹಳ",
                        ["k", "kh", "g", "gh", "ng", "ch", "chh", "j", "jh", "ny", "t", "th", "d", "dh", "n", "th",
                         "th", "d", "dh", "n", "p", "ph", "b", "bh", "m", "y", "r", "l", "v", "sh", "sh", "s", "h", "l"])),
             "ಂ": "n", "ಃ": "h", VIRAMA: ""}
_CONS_KN = set("ಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಲವಶಷಸಹಳ")
_SIGNS = set("ಾಿೀುೂೃೆೇೈೊೋೌ್")


def kannada_to_latin(word):
    out = []
    for i, c in enumerate(word):
        out.append(_KN_LATIN.get(c, ""))
        if c in _CONS_KN and (i + 1 == len(word) or word[i + 1] not in _SIGNS):
            out.append("a")                     # inherent vowel
    return "".join(out)


_lm = None


def charlm():
    """{"kn": Tulu in Kannada script, "tl": Tulu in English letters, "en": English}"""
    global _lm
    if _lm is None:
        _lm = json.loads(CHARLM_PATH.read_text(encoding="utf-8"))
        for m in _lm.values():
            for d in m.values():
                d["_total"] = sum(d.values())
    return _lm


def word_logprob(word, which="kn"):
    """Stupid-backoff log score of a word under one of the letter models."""
    lm, s, lp = charlm()[which], "^" * (ORDER - 1) + word + "$", 0.0
    for i in range(ORDER - 1, len(s)):
        c, penalty = s[i], 0.0
        for k in range(ORDER - 1, -1, -1):
            d = lm.get(s[i - k:i])
            if d and c in d:
                lp += penalty + math.log(d[c] / d["_total"])
                break
            penalty += math.log(0.4)
        else:
            lp += penalty + math.log(1e-6)
    return lp


def word_to_kannada(word):
    cands = spellings(word)
    if word[:1].lower() == "y" and word[1:2].lower() in ("e", "a"):
        cands += spellings(word[1:])            # "yenna" is often how ಎನ್ನ is typed
    return max(cands, key=word_logprob) if cands else word


def to_kannada(text):
    return _WORD.sub(lambda m: word_to_kannada(m.group(0)), text)


def is_roman_tulu(text):
    """True when text in English letters looks more like Tulu than like English."""
    words = [w.lower() for w in _WORD.findall(text)]
    if not words or set(words) <= ENGLISH_SHORT or re.search(r"[^\x00-\x7F]", text):
        return False
    tulu = sum(word_logprob(w, "tl") for w in words)
    eng = sum(word_logprob(w, "en") for w in words)
    return tulu > eng


# ---------------------------------------------------------------- names ("pradeep" -> ಪ್ರದೀಪ್)
# The model learned almost no Indian names: it translates "pradeep" as if it were a word, and drops
# names inside sentences. So a word that is not in the list of common English words
# (models/english_words.json: words the corpus writes in lowercase, i.e. never names) is treated as a
# name: it is swapped for a name the model handles well before translating, then swapped back,
# spelled in Kannada script.
EN_WORDS_PATH = Path(__file__).resolve().parent / "models" / "english_words.json"
STAND_INS = [("Neville", "ನೆವಿಲ್ಲೆ"), ("Dobby", "ಡಾಬಿ")]
_en_words = None


def english_words():
    global _en_words
    if _en_words is None:
        _en_words = set(json.loads(EN_WORDS_PATH.read_text(encoding="utf-8")))
    return _en_words


def name_spellings(word):
    w = word.lower()
    w = re.sub(r"(?<=[^aeiou])y$", "i", w)       # shetty -> shetti (but vinay stays vinay)
    cands = spellings(w, short_vowels=True)
    rules = [("ee", "ೀ"), ("oo", "ೂ"), ("esh", "ೇಶ")]  # pradeep, roopa, suresh: long vowels in names
    for key, must in rules:
        if key in w:
            keep = [c for c in cands if must in c]
            cands = keep or cands
    if w.endswith("i"):
        cands = [c for c in cands if c.endswith("ಿ")] or cands
    return cands


def name_to_kannada(word):
    cands = name_spellings(word)
    return max(cands, key=word_logprob) if cands else word


def find_names(text):
    """Latin words that are not common English words (and not tiny ones like 'a', 'I')."""
    words = english_words()
    return [w for w in dict.fromkeys(_WORD.findall(text))
            if len(w) > 1 and w.lower() not in words and w.lower() not in ENGLISH_SHORT]


def protect_names(text):
    """-> (text with up to two names swapped for stand-ins, [(stand-in Kannada, name Kannada, name)])"""
    swaps = []
    for (stand_en, stand_kn), name in zip(STAND_INS, find_names(text)):
        text = re.sub(rf"\b{re.escape(name)}\b", stand_en, text)
        swaps.append((stand_kn, name_to_kannada(name), name))
    return text, swaps


def restore_names(text, swaps, tgt):
    for (stand_en, _), (stand_kn, name_kn, name) in zip(STAND_INS, swaps):
        text = text.replace(stand_kn, name_kn).replace(stand_en, name)
    return text.replace("“", "").replace("”", "") if swaps else text
