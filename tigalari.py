"""Kannada-script Tulu <-> real Tulu-Tigalari script (Unicode 16.0, U+11380-U+113FF).

Encoding rules used
- Letters / vowel signs map by Unicode character name (KANNADA LETTER KA -> TULU-TIGALARI LETTER KA).
- Tigalari has no short e/o: ಎ ಏ ೆ ೇ -> EE, ಒ ಓ ೊ ೋ -> OO.
- Virama (್):
    before a consonant           -> U+113D0 CONJOINER  (font forms the conjunct; RA+CONJOINER -> repha)
    before ZWNJ                  -> U+113CE VIRAMA     (explicitly visible virama)
    word-final / dead consonant  -> U+113CF LOOPED VIRAMA (sūryavirāma) after ಕ ಗ ಟ ಣ ತ ದ ನ ಮ ಹ ಭ ಳ ರ,
                                    U+113CE VIRAMA otherwise (Tulu primer tables 10.2-10.3)
- Kannada digits -> ASCII digits (Tigalari has no digits of its own).

Back-conversion is ambiguous for e/ē and o/ō, so words found in the corpus are restored by
whole-word lookup; unknown words fall back to the short vowel (by far the most common in Tulu).
"""
import re
from functools import lru_cache

# split a token into leading punctuation, word, trailing punctuation
_PUNCT = re.compile(r"^([^\wಀ-೿𑎀-𑏿]*)(.*?)([^\wಀ-೿𑎀-𑏿]*)$", re.S)

TG_START, TG_END = 0x11380, 0x113FF
CONJOINER, VIRAMA, LOOPED_VIRAMA, REPHA, GEMINATION = 0x113D0, 0x113CE, 0x113CF, 0x113D1, 0x113D2
KN_VIRAMA, ZWNJ, ZWJ = 0x0CCD, 0x200C, 0x200D

# Generated from UnicodeData 16.0 by matching character names (see module docstring).
_K2T = {0x0C82: 0x113CC, 0x0C83: 0x113CD, 0x0C85: 0x11380, 0x0C86: 0x11381, 0x0C87: 0x11382, 0x0C88: 0x11383,
        0x0C89: 0x11384, 0x0C8A: 0x11385, 0x0C8B: 0x11386, 0x0C8C: 0x11388, 0x0C8E: 0x1138B, 0x0C8F: 0x1138B,
        0x0C90: 0x1138E, 0x0C92: 0x11390, 0x0C93: 0x11390, 0x0C94: 0x11391, 0x0C95: 0x11392, 0x0C96: 0x11393,
        0x0C97: 0x11394, 0x0C98: 0x11395, 0x0C99: 0x11396, 0x0C9A: 0x11397, 0x0C9B: 0x11398, 0x0C9C: 0x11399,
        0x0C9D: 0x1139A, 0x0C9E: 0x1139B, 0x0C9F: 0x1139C, 0x0CA0: 0x1139D, 0x0CA1: 0x1139E, 0x0CA2: 0x1139F,
        0x0CA3: 0x113A0, 0x0CA4: 0x113A1, 0x0CA5: 0x113A2, 0x0CA6: 0x113A3, 0x0CA7: 0x113A4, 0x0CA8: 0x113A5,
        0x0CAA: 0x113A6, 0x0CAB: 0x113A7, 0x0CAC: 0x113A8, 0x0CAD: 0x113A9, 0x0CAE: 0x113AA, 0x0CAF: 0x113AB,
        0x0CB0: 0x113AC, 0x0CB1: 0x113B4, 0x0CB2: 0x113AD, 0x0CB3: 0x113B3, 0x0CB5: 0x113AE, 0x0CB6: 0x113AF,
        0x0CB7: 0x113B0, 0x0CB8: 0x113B1, 0x0CB9: 0x113B2, 0x0CBD: 0x113B7, 0x0CBE: 0x113B8, 0x0CBF: 0x113B9,
        0x0CC0: 0x113BA, 0x0CC1: 0x113BB, 0x0CC2: 0x113BC, 0x0CC3: 0x113BD, 0x0CC4: 0x113BE, 0x0CC6: 0x113C2,
        0x0CC7: 0x113C2, 0x0CC8: 0x113C5, 0x0CCA: 0x113C7, 0x0CCB: 0x113C7, 0x0CCC: 0x113C8, 0x0CE0: 0x11387,
        0x0CE1: 0x11389, 0x0CE2: 0x113BF, 0x0CE3: 0x113C0,
        0x0CDE: 0x113B5,  # ೞ (Unicode name "LETTER FA" is a known misnomer) -> LLLA
        0x0C81: 0x113CA}  # candrabindu -> candra anunasika
for _d in range(10):
    _K2T[0x0CE6 + _d] = ord("0") + _d

# reverse: prefer the short vowels ಎ ೆ ಒ ೊ for the merged e/o
_T2K = {}
for k, t in _K2T.items():
    if 0x11380 <= t <= TG_END and (t not in _T2K or k in (0x0C8E, 0x0C92, 0x0CC6, 0x0CCA)):
        _T2K[t] = k
_T2K.update({CONJOINER: KN_VIRAMA, VIRAMA: KN_VIRAMA, LOOPED_VIRAMA: KN_VIRAMA, 0x113C9: 0x0CCC})

_KN_CONS = set(range(0x0C95, 0x0CBA)) | {0x0CDE}
_SURYA = {ord(c) for c in "ಕಗಟಣತದನಮಹಭಳರ"}


def is_tigalari(ch):
    return TG_START <= ord(ch) <= TG_END


def kannada_to_tigalari(text: str) -> str:
    out = []
    n = len(text)
    i = 0
    while i < n:
        c = ord(text[i])
        if c == KN_VIRAMA:
            j = i + 1
            while j < n and ord(text[j]) == ZWJ:
                j += 1
            nxt = ord(text[j]) if j < n else None
            prev = ord(text[i - 1]) if i else None
            if nxt in _KN_CONS:
                out.append(chr(CONJOINER))
            elif nxt == ZWNJ:
                out.append(chr(VIRAMA))
                j += 1
            else:
                out.append(chr(LOOPED_VIRAMA if prev in _SURYA else VIRAMA))
            i = j
            continue
        if c in (ZWJ, 0x0CBC):  # joiners / nukta: no Tigalari equivalent
            i += 1
            continue
        out.append(chr(_K2T.get(c, c)))
        i += 1
    return "".join(out)


def _rule_to_kannada(word: str) -> str:
    out = []
    for ch in word:
        c = ord(ch)
        if c == REPHA:
            out.append("ರ್")
        elif c == GEMINATION and out:
            out.append("್" + out[-1][-1])
        elif c in _T2K:
            out.append(chr(_T2K[c]))
        else:
            out.append(ch)
    return "".join(out)


@lru_cache(maxsize=1)
def _word_index():
    """Tigalari spelling -> most frequent Kannada-script spelling in the corpus."""
    import collections
    import pandas as pd
    from common import DATA_DIR
    counts = collections.Counter()
    try:
        df = pd.read_csv(DATA_DIR / "parallel.csv")
        for s in df.tcy.dropna().astype(str):
            counts.update(m.group(2) for m in map(_PUNCT.match, s.split()) if m.group(2))
    except FileNotFoundError:
        pass
    index = {}
    for w, _ in counts.most_common():
        index.setdefault(kannada_to_tigalari(w), w)
    return index


def tigalari_to_kannada(text: str) -> str:
    idx = _word_index()
    out = []
    for tok in text.split(" "):
        pre, core, post = _PUNCT.match(tok).groups()
        out.append(pre + (idx.get(core) or _rule_to_kannada(core)) + post)
    return " ".join(out)
