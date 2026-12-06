"""Teach the text-recognition model to read handwritten Tulu-Tigalari letters.

    python ocr_handwriting.py --minutes 30

Data: data/handwriting/tulu_alphabet.csv (private, git-ignored): 699 hand-drawn Tigalari letters,
35x35 pixels, one picture per letter, in alphabet-chart order: 19 vowels, then 34 consonants
(ka ... ḷa) with 20 forms each. The file numbers them 1-699 without saying which letter is which,
so the labels below come from that order. Forms we could not identify for certain are left out.

Training continues from models/ocr.pt and mixes in the usual printed text, so printed reading
is kept. Each step builds new "handwritten" words by joining letters with random size, slant,
stroke thickness, spacing, paper and blur.
"""
import argparse
import csv
import json
import math
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader

from common import DATA_DIR
from tigalari import kannada_to_tigalari
from ocr import (SynthText, CRNN, CKPT, CHARSET_PATH, MAX_W, build_corpus_and_charset, collate,
                 greedy_decode, cer)

HW_CSV = DATA_DIR / "handwriting" / "tulu_alphabet.csv"

CONSONANTS = "ಕ ಖ ಗ ಘ ಙ ಚ ಛ ಜ ಝ ಞ ಟ ಠ ಡ ಢ ಣ ತ ಥ ದ ಧ ನ ಪ ಫ ಬ ಭ ಮ ಯ ರ ಲ ವ ಶ ಷ ಸ ಹ ಳ".split()
# position in each 20-picture consonant block -> vowel sign (0, 11, 12, 19: not identified, skipped)
SIGNS = {1: "", 2: "ಾ", 3: "ಿ", 4: "ೀ", 5: "ು", 6: "ೂ", 7: "ೃ", 8: "ೄ", 9: "ೆ", 10: "ೇ",
         13: "ೈ", 14: "ೊ", 15: "ೋ", 16: "ೌ", 17: "ಂ", 18: "ಃ"}
# picture number (1-19) -> vowel (5, 6, 7, 12, 13, 14: not identified, skipped)
VOWELS = {1: "ಅ", 2: "ಆ", 3: "ಇ", 4: "ಈ", 8: "ಋ", 9: "ೠ", 10: "ಎ", 11: "ಏ",
          15: "ಒ", 16: "ಓ", 17: "ಔ", 18: "ಅಂ", 19: "ಅಃ"}


def load_glyphs():
    """-> list of (ink 35x35 float 0..1, Tigalari text)."""
    with open(HW_CSV, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    out = []
    for i, r in enumerate(rows):
        num = i + 1
        if num <= 19:
            kn = VOWELS.get(num)
        else:
            block, pos = divmod(num - 20, 20)
            kn = CONSONANTS[block] + SIGNS[pos] if block < len(CONSONANTS) and pos in SIGNS else None
        if kn:
            ink = np.array([float(v) for v in r[1:]], np.float32).reshape(35, 35) / 255.0
            out.append((ink, kannada_to_tigalari(kn)))
    return out


class HandText(SynthText):
    """Mixes printed synthetic lines with words built from the handwritten letters."""

    def __init__(self, corpus, charset, glyphs, hand_frac=0.5, seed=None, length=None):
        super().__init__(corpus, charset, seed, length)
        self.glyphs, self.hand_frac = glyphs, hand_frac

    def glyph(self, ink, h):
        r = self.rng
        cols = np.nonzero(ink.max(0) > 0.2)[0]
        if len(cols):
            ink = ink[:, max(0, cols[0] - 1):cols[-1] + 2]
        hh = max(8, int(h * r.uniform(0.9, 1.1)))
        ww = max(4, int(ink.shape[1] * hh / 35 * r.uniform(0.85, 1.15)))
        g = cv2.resize(ink, (ww, hh), interpolation=cv2.INTER_LINEAR)
        t = r.randint(1, max(1, round(hh / 14)))          # pen thickness
        if t > 1:
            g = cv2.dilate(g, np.ones((t, t), np.uint8))
        if r.random() < 0.7:                              # slant / tilt
            pad = hh // 4
            g = np.pad(g, ((0, 0), (pad, pad)))
            M = cv2.getRotationMatrix2D((g.shape[1] / 2, hh / 2), r.uniform(-6, 6), 1.0)
            M[0, 1] += r.uniform(-0.2, 0.2)
            g = cv2.warpAffine(g, M, (g.shape[1], hh))
            cols = np.nonzero(g.max(0) > 0.2)[0]
            if len(cols):
                g = g[:, cols[0]:cols[-1] + 1]
        return np.clip(g, 0, 1)

    def make_hand(self):
        r = self.rng
        n = r.choice([1, 2, 2, 3, 3, 4, 5, 6])
        h = r.randint(26, 64)
        parts, text = [], ""
        for k in range(n):
            ink, lab = r.choice(self.glyphs)
            if k and r.random() < 0.2:
                parts.append(np.zeros((h, int(h * r.uniform(0.4, 0.8))), np.float32))
                text += " "
            elif k:
                parts.append(np.zeros((h, int(h * r.uniform(0.0, 0.15)) + 1), np.float32))
            g = self.glyph(ink, h)
            dy = r.randint(-h // 12, h // 12)
            canvas = np.zeros((h, g.shape[1]), np.float32)
            src = g[max(0, -dy):h - max(0, dy)]
            canvas[max(0, dy):max(0, dy) + src.shape[0]] = src[:h - max(0, dy)]
            parts.append(canvas)
            text += lab
        return self.style(np.concatenate(parts, 1)), text

    def __iter__(self):
        self._setup()
        n = 0
        while self.length is None or n < self.length:
            try:
                if self.rng.random() < self.hand_frac:
                    x, text = self.make_hand()
                else:
                    text = self.sample_text()
                    x = self.make(text)
            except Exception:
                continue
            if x.shape[-1] > MAX_W:
                continue
            y = [self.idx[c] for c in text if c in self.idx]
            if not y or x.shape[-1] // 2 < 2 * len(y) + 1:
                continue
            n += 1
            yield x, torch.tensor(y), text


def load_model(charset_extra):
    ck = torch.load(CKPT, map_location="cpu")
    charset = ck.get("charset") or json.loads(CHARSET_PATH.read_text(encoding="utf-8"))
    model = CRNN(ck["n_classes"])
    model.load_state_dict(ck["model"])
    new = [c for c in charset_extra if c not in charset]
    if new:  # grow the output layer, keeping every trained row (new letters go at the end)
        old_fc = model.fc
        model.fc = nn.Linear(old_fc.in_features, old_fc.out_features + len(new))
        with torch.no_grad():
            model.fc.weight[:old_fc.out_features] = old_fc.weight
            model.fc.bias[:old_fc.out_features] = old_fc.bias
            model.fc.weight[old_fc.out_features:].normal_(0, 0.01)
            model.fc.bias[old_fc.out_features:] = old_fc.bias[1:].mean()
        charset = charset + new
        print("added letters:", " ".join(f"U+{ord(c):04X}" for c in new))
    return model, charset, ck


def evaluate(model, val, charset):
    model.eval()
    errs, exact = [], 0
    with torch.no_grad():
        for i in range(0, len(val), 32):
            X, _, il, _, texts = collate(val[i:i + 32])
            logp = model(X)
            for j, t in enumerate(texts):
                p = greedy_decode(logp[j], charset, il[j].item())
                errs.append(cer(p, t))
                exact += p == t
    model.train()
    return sum(errs) / len(errs), exact / len(val)


def main(minutes, threads, batch_size, workers):
    torch.set_num_threads(threads)
    glyphs = load_glyphs()
    print(f"handwritten letters used: {len(glyphs)} of 699")
    corpus, _ = build_corpus_and_charset()
    model, charset, ck = load_model(sorted({c for _, t in glyphs for c in t}))
    CHARSET_PATH.write_text(json.dumps(charset, ensure_ascii=False), encoding="utf-8")

    val_print = sorted(SynthText(corpus, charset, seed=1234, length=300), key=lambda v: v[0].shape[-1])
    val_hand = sorted(HandText(corpus, charset, glyphs, hand_frac=1.0, seed=99, length=300),
                      key=lambda v: v[0].shape[-1])
    p0, _ = evaluate(model, val_print, charset)
    h0, e0 = evaluate(model, val_hand, charset)
    print(f"before: printed CER {p0:.3f} | handwritten CER {h0:.3f}, exact {e0:.0%}", flush=True)

    dl = DataLoader(HandText(corpus, charset, glyphs), batch_size=batch_size, collate_fn=collate,
                    num_workers=workers, persistent_workers=workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    deadline = t0 + minutes * 60
    best, step = 9.9, 0
    for X, Y, il, tl, _ in dl:
        frac = min(1.0, (time.time() - t0) / (deadline - t0))
        lr = 5e-4 * min(1, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = ctc(model(X).transpose(0, 1), Y, il, tl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step} ctc {loss.item():.3f} {(time.time() - t0) / 60:.1f}min", flush=True)
        done = time.time() >= deadline
        if step % 400 == 0 or done:
            p, _ = evaluate(model, val_print, charset)
            h, e = evaluate(model, val_hand, charset)
            print(f"  printed CER {p:.3f} | handwritten CER {h:.3f}, exact {e:.0%}", flush=True)
            score = p + h
            if p < p0 + 0.02 and score < best:   # never trade away printed accuracy
                best = score
                torch.save({"model": model.state_dict(), "n_classes": len(charset), "charset": charset,
                            "cer": p, "hand_cer": h, "step": ck.get("step", 0) + step}, CKPT)
                print("  saved checkpoint", flush=True)
        if done:
            break
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.minutes, a.threads, a.batch, a.workers)
