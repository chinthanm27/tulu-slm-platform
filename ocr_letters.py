"""Teach the text-recognition model the 50 Tulu-Tigalari letters from the letter-image set.

    python ocr_letters.py --minutes 30

Data: "model tran/Tulu_part1..5" (private, git-ignored): 10,000 64x64 pictures of single Tigalari
letters (160 train / 20 val / 20 test per letter), labelled in Tulu_part1/labels.csv.
Training continues from models/ocr.pt. Each step mixes: printed text lines (as before), words built
from the handwritten letters (ocr_handwriting.py), and words built from these letter pictures
(the train split only). The test split is kept apart and used to measure letter accuracy.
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
from torch.utils.data import DataLoader

from common import ROOT
from ocr import SynthText, CKPT, CHARSET_PATH, MAX_W, build_corpus_and_charset, collate, greedy_decode, preprocess
from ocr_handwriting import HandText, load_glyphs, load_model, evaluate

LETTER_DIR = ROOT / "model tran"


def load_letters(split):
    """-> list of (grayscale uint8 image, letter, path)."""
    out = []
    with open(LETTER_DIR / "Tulu_part1" / "labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            p = next((LETTER_DIR / f"Tulu_part{k}" / r["path"] for k in range(1, 6)
                      if (LETTER_DIR / f"Tulu_part{k}" / r["path"]).exists()), None)
            if p is None:
                continue
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
            out.append((img, r["character"], p))
    return out


def load_binary(split):
    """model tran/M/tulu.npz: the same letters as 32x32 black-and-white pictures -> (dark-on-light image, letter)."""
    d = np.load(LETTER_DIR / "M" / "tulu.npz")
    with open(LETTER_DIR / "M" / "classes.csv", encoding="utf-8") as f:
        chars = {int(r["id"]): r["character"] for r in csv.DictReader(f)}
    out = []
    for x, y in zip(d["X_" + split], d["y_" + split]):
        img = np.where(x, 0, 255).astype(np.uint8)
        img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST)
        out.append((np.pad(img, 8, constant_values=255), chars[int(y)], None))
    return out


def to_ink(img):
    """dark-on-light picture -> ink map 0..1 cropped to the letter."""
    g = img.astype(np.float32)
    lo, hi = g.min(), g.max()
    ink = np.clip((hi - g) / max(hi - lo, 1), 0, 1)
    ink[ink < 0.15] = 0
    ys, xs = np.nonzero(ink > 0.3)
    if len(ys):
        ink = ink[max(0, ys.min() - 1):ys.max() + 2, max(0, xs.min() - 1):xs.max() + 2]
    return cv2.resize(ink, (max(4, round(ink.shape[1] * 35 / ink.shape[0])), 35))


class MixText(HandText):
    """printed lines + handwritten-letter words + letter-picture words (sometimes a single letter)."""

    def __init__(self, corpus, charset, hand, letters, seed=None, length=None):
        super().__init__(corpus, charset, hand, hand_frac=0.0, seed=seed, length=length)
        self.hand, self.letters = hand, letters

    def __iter__(self):
        self._setup()
        n = 0
        while self.length is None or n < self.length:
            p = self.rng.random()
            try:
                if p < 0.35:
                    self.glyphs = self.letters
                    x, text = self.make_hand()
                elif p < 0.6:
                    self.glyphs = self.hand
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


def letter_accuracy(model, test, charset):
    """Reads each held-out letter picture exactly as the app would (no extra processing)."""
    model.eval()
    ok = 0
    per = {}
    with torch.no_grad():
        for i in range(0, len(test), 64):
            chunk = test[i:i + 64]
            xs = [preprocess(img) for img, _, _ in chunk]
            X, _, il, _, _ = collate([(x, torch.tensor([1]), "") for x in xs])
            logp = model(X)
            for j, (_, ch, _) in enumerate(chunk):
                good = greedy_decode(logp[j], charset, il[j].item()) == ch
                ok += good
                per.setdefault(ch, []).append(good)
    model.train()
    return ok / len(test), {c: sum(v) / len(v) for c, v in per.items()}


def main(minutes, threads, batch_size, workers):
    torch.set_num_threads(threads)
    hand = load_glyphs()
    train_l = [(to_ink(img), ch) for img, ch, _ in load_letters("train") + load_binary("train")]
    test_l = load_letters("test")
    test_b = load_binary("test")
    print(f"letter pictures (colour + black-and-white): {len(train_l)} train, {len(test_l)} test; handwritten letters: {len(hand)}")
    corpus, _ = build_corpus_and_charset()
    model, charset, ck = load_model(sorted({c for _, c in train_l}))

    val_print = sorted(SynthText(corpus, charset, seed=1234, length=300), key=lambda v: v[0].shape[-1])
    val_hand = sorted(HandText(corpus, charset, hand, hand_frac=1.0, seed=99, length=300),
                      key=lambda v: v[0].shape[-1])
    p0, _ = evaluate(model, val_print, charset)
    h0, _ = evaluate(model, val_hand, charset)
    a0, _ = letter_accuracy(model, test_l, charset)
    b0, _ = letter_accuracy(model, test_b, charset)
    print(f"before: printed CER {p0:.3f} | handwritten CER {h0:.3f} | letter test accuracy {a0:.1%}"
          f" | black-and-white letters {b0:.1%}", flush=True)

    dl = DataLoader(MixText(corpus, charset, hand, train_l), batch_size=batch_size, collate_fn=collate,
                    num_workers=workers, persistent_workers=workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    deadline = t0 + minutes * 60
    best, step = a0 + b0 - p0 - h0, 0          # save only what beats the current model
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
            h, _ = evaluate(model, val_hand, charset)
            a, _ = letter_accuracy(model, test_l, charset)
            b, _ = letter_accuracy(model, test_b, charset)
            print(f"  printed CER {p:.3f} | handwritten CER {h:.3f} | letter test accuracy {a:.1%}"
                  f" | black-and-white letters {b:.1%}", flush=True)
            score = a + b - p - h
            if p < p0 + 0.01 and h < h0 + 0.02 and score > best:   # keep what it already reads
                best = score
                torch.save({"model": model.state_dict(), "n_classes": len(charset), "charset": charset,
                            "cer": p, "hand_cer": h, "letter_acc": a, "step": ck.get("step", 0) + step}, CKPT)
                CHARSET_PATH.write_text(json.dumps(charset, ensure_ascii=False), encoding="utf-8")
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
