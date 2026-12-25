"""Tulu translation SLM: a small encoder-decoder Transformer trained from scratch.

Directions: en->tcy, tcy->en, kn->tcy, tcy->kn  (tcy = Tulu, Kannada script).
Train:   python translator.py --minutes 40
"""
import romanize
import argparse
import csv
from pathlib import Path
import math
import random
import re
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (DATA_DIR, MODEL_DIR, clean, norm_key, detect_script,
                    to_kannada, all_scripts)

TOK_PATH = MODEL_DIR / "translator_tokenizer.json"
CORRECTIONS_PATH = Path(__file__).resolve().parent / "corrections.csv"  # your fixes; always win
CKPT_PATH = MODEL_DIR / "translator.pt"
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>", "<2en>", "<2kn>", "<2tcy>"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
LANGS = ("en", "kn", "tcy")
MAX_LEN = 100


# ---------------------------------------------------------------- tokenizer
def train_tokenizer(texts, vocab_size=8000):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2)
    tok.train_from_iterator(texts, trainer)
    tok.save(str(TOK_PATH))
    return tok


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOK_PATH))


# ---------------------------------------------------------------- model
class Seq2Seq(nn.Module):
    def __init__(self, vocab, d=256, heads=4, layers=3, ff=1024, drop=0.1, max_len=128):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, heads=heads, layers=layers, ff=ff, drop=drop, max_len=max_len)
        self.d = d
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(drop)
        self.tf = nn.Transformer(d, heads, layers, layers, ff, drop, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, vocab, bias=False)
        self.out.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)

    def embed(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        return self.drop(self.emb(x) * math.sqrt(self.d) + self.pos(pos))

    def encode(self, src):
        mask = src == PAD
        return self.tf.encoder(self.embed(src), src_key_padding_mask=mask), mask

    def decode(self, tgt, mem, src_mask):
        T = tgt.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt.device), 1)
        h = self.tf.decoder(self.embed(tgt), mem, tgt_mask=causal,
                            tgt_key_padding_mask=tgt == PAD, memory_key_padding_mask=src_mask)
        return self.out(h)

    def forward(self, src, tgt_in):
        mem, mask = self.encode(src)
        return self.decode(tgt_in, mem, mask)

    @torch.no_grad()
    def beam_search(self, src, beam=4, max_len=MAX_LEN, len_penalty=0.8):
        """src: (1, S). Returns best token list (without BOS/EOS)."""
        mem, mask = self.encode(src)
        beams = [([BOS], 0.0)]
        done = []
        for _ in range(max_len):
            seqs = torch.tensor([b[0] for b in beams])
            logp = F.log_softmax(self.decode(seqs, mem.expand(len(beams), -1, -1),
                                             mask.expand(len(beams), -1))[:, -1], -1)
            cand = []
            for i, (seq, score) in enumerate(beams):
                top = torch.topk(logp[i], beam)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((seq + [idx], score + lp))
            cand.sort(key=lambda c: c[1], reverse=True)
            beams = []
            for seq, score in cand:
                if seq[-1] == EOS:
                    done.append((seq, score / (len(seq) ** len_penalty)))
                else:
                    beams.append((seq, score))
                if len(beams) == beam:
                    break
            if len(done) >= beam or not beams:
                break
        if not done:
            done = [(s, sc / (len(s) ** len_penalty)) for s, sc in beams]
        best = max(done, key=lambda d: d[1])[0]
        return [t for t in best if t not in (BOS, EOS)]


# ---------------------------------------------------------------- data
def make_examples(df, tok):
    tag = {l: tok.token_to_id(f"<2{l}>") for l in LANGS}
    pairs = []
    for row in df.itertuples():
        en, kn, tcy = str(row.en), str(row.kn) if isinstance(row.kn, str) else "", str(row.tcy)
        pairs += [("en", en, "tcy", tcy), ("tcy", tcy, "en", en)]
        if kn:
            pairs += [("kn", kn, "tcy", tcy), ("tcy", tcy, "kn", kn)]
    out = []
    encs_src = tok.encode_batch([p[1] for p in pairs])
    encs_tgt = tok.encode_batch([p[3] for p in pairs])
    for (sl, _, tl, _), es, et in zip(pairs, encs_src, encs_tgt):
        s, t = es.ids[:MAX_LEN - 2], et.ids[:MAX_LEN - 2]
        out.append(([tag[tl]] + s + [EOS], [BOS] + t + [EOS]))
    return out


def batches(examples, max_tokens=2500, shuffle=True):
    idx = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + random.random() * 4)
    groups, cur, cur_max = [], [], 0
    for i in idx:
        L = max(len(examples[i][0]), len(examples[i][1]))
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        groups.append(cur)
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        S = max(len(examples[i][0]) for i in g)
        T = max(len(examples[i][1]) for i in g)
        src = torch.full((len(g), S), PAD)
        tgt = torch.full((len(g), T), PAD)
        for j, i in enumerate(g):
            s, t = examples[i]
            src[j, :len(s)] = torch.tensor(s)
            tgt[j, :len(t)] = torch.tensor(t)
        yield src, tgt


def evaluate(model, val):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for src, tgt in batches(val, shuffle=False):
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                                   ignore_index=PAD, reduction="sum")
            tot += loss.item()
            n += (tgt[:, 1:] != PAD).sum().item()
    model.train()
    return tot / max(n, 1)


EVERYDAY_PATH = DATA_DIR / "everyday.csv"
EVERYDAY_REPEAT = 20   # everyday sentences are few, so the model sees each one many times


def load_everyday():
    """Checked everyday sentences (data/everyday.csv, column checked = yes) plus saved
    English<->Tulu corrections, as en/kn/tcy rows."""
    rows = []
    if EVERYDAY_PATH.exists():
        ev = pd.read_csv(EVERYDAY_PATH, dtype=str).fillna("")
        ok = ev[ev.checked.str.strip().str.lower().isin(["yes", "y", "1", "true", "ok"])]
        rows += ok[["en", "kn", "tcy"]].to_dict("records")
        print(f"everyday sentences: {len(ok)} checked of {len(ev)}")
    if CORRECTIONS_PATH.exists():
        fx = pd.read_csv(CORRECTIONS_PATH, dtype=str).fillna("")
        for r in fx.itertuples():
            if {r.src, r.tgt} == {"en", "tcy"}:
                en, tcy = (r.src_text, r.translation) if r.src == "en" else (r.translation, r.src_text)
                rows.append({"en": en, "kn": "", "tcy": tcy})
    rows = [r for r in rows if r["en"].strip() and r["tcy"].strip()]
    return pd.DataFrame(rows, columns=["en", "kn", "tcy"]).replace("", None)


def train(minutes, threads, lr, resume):
    torch.set_num_threads(threads)
    random.seed(0)
    torch.manual_seed(0)
    tr = pd.read_csv(DATA_DIR / "train.csv")
    va = pd.read_csv(DATA_DIR / "val.csv")
    extra = load_everyday()
    if len(extra):
        tr = pd.concat([tr] + [extra] * EVERYDAY_REPEAT, ignore_index=True)
        print(f"added {len(extra)} everyday pairs x{EVERYDAY_REPEAT}")
    if TOK_PATH.exists() and resume:
        tok = load_tokenizer()
    else:
        texts = pd.concat([tr.en, tr.kn.dropna(), tr.tcy]).astype(str).tolist()
        tok = train_tokenizer(texts)
    train_ex, val_ex = make_examples(tr, tok), make_examples(va.head(400), tok)
    print(f"train examples {len(train_ex)}, val {len(val_ex)}, vocab {tok.get_vocab_size()}")

    model = Seq2Seq(tok.get_vocab_size())
    if resume and CKPT_PATH.exists():
        model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu")["model"])
        print("resumed from checkpoint")
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    deadline = time.time() + minutes * 60
    step, best, warm = 0, float("inf"), 400
    t0 = time.time()
    epoch = 0
    while time.time() < deadline:
        epoch += 1
        for src, tgt in batches(train_ex):
            frac = min(1.0, (time.time() - t0) / (deadline - t0))
            cur_lr = lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = cur_lr
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                                   ignore_index=PAD, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 25 == 0:
                print(f"ep {epoch} step {step} loss {loss.item():.3f} lr {cur_lr:.2e} "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
            if step % 300 == 0 or time.time() >= deadline:
                vl = evaluate(model, val_ex)
                print(f"  val loss {vl:.3f} (ppl {math.exp(vl):.1f})", flush=True)
                if vl < best:
                    best = vl
                    torch.save({"model": model.state_dict(), "cfg": model.cfg, "val_loss": vl, "step": step},
                               CKPT_PATH)
                    print("  saved checkpoint", flush=True)
                demo(model, tok)
            if time.time() >= deadline:
                break
    print(f"done. best val loss {best:.3f}")


def demo(model, tok):
    model.eval()
    for text, tgt in [("Where are you going?", "tcy"), ("Harry looked at Ron", "tcy"), ("ಎನ್ನ ಪುದರ್ ರಾಮ", "en")]:
        ids = [tok.token_to_id(f"<2{tgt}>")] + tok.encode(text).ids + [EOS]
        out = model.beam_search(torch.tensor([ids]), beam=2, max_len=40)
        print(f"    {text} -> {tok.decode(out)}", flush=True)
    model.train()


# ---------------------------------------------------------------- inference service
_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+")


class Translator:
    def __init__(self):
        # the dataset is private and may be absent (e.g. a fresh clone): then only the model + corrections are used
        par_path = DATA_DIR / "parallel.csv"
        self.par = pd.read_csv(par_path).fillna("") if par_path.exists() else pd.DataFrame(columns=list(LANGS))
        self.dic = pd.read_csv(DATA_DIR / "dictionary.csv").fillna("") if (DATA_DIR / "dictionary.csv").exists() \
            else pd.DataFrame(columns=["en", "kn", "tcy", "pronunciation"])
        self.memory = {}
        for lang in LANGS:
            self.memory[lang] = {}
            for i, s in enumerate(self.par[lang]):
                if s:
                    self.memory[lang].setdefault(norm_key(s), i)
        self.word = {lang: {norm_key(w): i for i, w in enumerate(self.dic[lang]) if w} for lang in LANGS}
        self.fixes = {}
        if CORRECTIONS_PATH.exists():
            with open(CORRECTIONS_PATH, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self._remember(row["src"], row["src_text"], row["tgt"], row["translation"])
        self.model = self.tok = None
        self.model_info = None
        if CKPT_PATH.exists() and TOK_PATH.exists():
            ck = torch.load(CKPT_PATH, map_location="cpu")
            self.tok = load_tokenizer()
            self.model = Seq2Seq(**ck["cfg"])
            self.model.load_state_dict(ck["model"])
            self.model.eval()
            self.model_info = {"val_loss": round(ck["val_loss"], 3), "step": ck["step"]}

    def similar(self, text, lang, k=3):
        from rapidfuzz import process, fuzz
        keys = list(self.memory[lang].keys())
        hits = process.extract(norm_key(text), keys, scorer=fuzz.ratio, limit=k)
        return [dict(score=round(s), **{l: self.par.iloc[self.memory[lang][key]][l] for l in LANGS})
                for key, s, _ in hits]

    def _remember(self, src, src_text, tgt, translation):
        self.fixes[(src, tgt, norm_key(src_text))] = translation
        self.fixes.setdefault((tgt, src, norm_key(translation)), src_text)  # reverse direction too

    def add_correction(self, src, src_text, tgt, translation):
        src_text, translation = clean(src_text), clean(translation)
        if src == "tcy":
            src_text = to_kannada(src_text)
        if tgt == "tcy":
            translation = to_kannada(translation)
        if not src_text or not translation:
            raise ValueError("both texts are required")
        new = not CORRECTIONS_PATH.exists()
        with open(CORRECTIONS_PATH, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["src", "src_text", "tgt", "translation"])
            w.writerow([src, src_text, tgt, translation])
        self.fixes[(tgt, src, norm_key(translation))] = src_text
        self.fixes[(src, tgt, norm_key(src_text))] = translation

    def _one(self, sent, src, tgt):
        key = norm_key(sent)
        if (src, tgt, key) in self.fixes:
            return self.fixes[(src, tgt, key)], "your correction"
        if key in self.word[src] and self.dic.iloc[self.word[src][key]][tgt]:
            return self.dic.iloc[self.word[src][key]][tgt], "dictionary"
        if key in self.memory[src]:
            val = self.par.iloc[self.memory[src][key]][tgt]
            if val:
                return val, "memory"
        if self.model is None:
            from rapidfuzz import process, fuzz
            hit = process.extractOne(key, list(self.memory[src].keys()), scorer=fuzz.ratio)
            return (self.par.iloc[self.memory[src][hit[0]]][tgt], f"closest match ({round(hit[1])}%)") if hit \
                else ("", "none")
        ids = [self.tok.token_to_id(f"<2{tgt}>")] + self.tok.encode(sent).ids[:MAX_LEN - 2] + [EOS]
        out = self.model.beam_search(torch.tensor([ids]), beam=4)
        return self.tok.decode(out), "neural"

    def translate(self, text, src, tgt, names=True):
        text = clean(text)
        if not text:
            return {"error": "empty text"}
        if names and src in ("en", "auto") and detect_script(text) == "latin" and not romanize.is_roman_tulu(text)                 and tgt in ("kn", "tcy"):
            res = self._translate_with_names(text, src, tgt)
            if res:
                return res
        read_as = None
        if src in ("en", "auto", "tcy") and romanize.is_roman_tulu(text):
            # Tulu typed in English letters ("encha ullar"): spell it in Kannada script first
            text = read_as = romanize.to_kannada(text)
            src = "tcy"
            if tgt == "tcy":
                return {"source_lang": "tcy", "target_lang": "tcy", "translation": text,
                        "methods": ["read as Tulu"], "read_as": read_as, **all_scripts(text)}
        if src == "auto":
            sc = detect_script(text)
            src = "en" if sc == "latin" else "tcy"
        if src == "tcy":
            text = to_kannada(text)  # accepts Kannada script, Tulu Lipi or real Tigalari
        if src == tgt:
            return {"error": "source and target are the same"}
        if "tcy" not in (src, tgt):  # en<->kn: pivot through Tulu
            mid = self.translate(text, src, "tcy")
            res = self.translate(mid["kannada_script"], "tcy", tgt)
            res["pivot"] = mid["kannada_script"]
            return res
        parts = [p for p in _SENT_SPLIT.split(text) if p.strip()]
        outs, methods = [], []
        for p in parts:
            o, m = self._one(p, src, tgt)
            outs.append(o)
            methods.append(m)
        result = " ".join(outs)
        res = {"source_lang": src, "target_lang": tgt, "translation": result,
               "methods": methods + (["read as Tulu"] if read_as else [])}
        if read_as:
            res["read_as"] = read_as
        if tgt == "tcy":
            res.update(all_scripts(result))
        else:
            res["kannada_script"] = result
        return res

    def _translate_with_names(self, text, src, tgt):
        """Names the model does not know ("pradeep") are kept as names, spelled in Kannada script."""
        words = romanize._WORD.findall(text)
        found = romanize.find_names(text)
        if not found:
            return None
        if len(words) == 1:                                 # just a name: no translation needed
            name = romanize.name_to_kannada(words[0])
            res = {"source_lang": "en", "target_lang": tgt, "translation": name, "methods": ["name"]}
            res.update(all_scripts(name) if tgt == "tcy" else {"kannada_script": name})
            return res
        protected, swaps = romanize.protect_names(text)
        res = self.translate(protected, src, tgt, names=False)
        if "translation" not in res:
            return res
        res["translation"] = romanize.restore_names(res["translation"], swaps, tgt)
        if tgt == "tcy":
            res.update(all_scripts(res["translation"]))
        else:
            res["kannada_script"] = res["translation"]
        if "pivot" in res:
            res["pivot"] = romanize.restore_names(res["pivot"], swaps, "tcy")
        res["methods"] = res["methods"] + ["name"]
        return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    train(a.minutes, a.threads, a.lr, a.resume)
