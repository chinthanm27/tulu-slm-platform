"""Tulu text recognition (OCR): CRNN + CTC, trained on synthetic images rendered
from your Tulu corpus in both Kannada script and Tulu Lipi.

Train:   python ocr.py --minutes 60
"""
import argparse
import json
import math
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

from common import (ROOT, DATA_DIR, MODEL_DIR, FONT_PATH, kannada_to_lipi,
                    detect_script, to_kannada, all_scripts, KN_START, KN_END)
from tigalari import kannada_to_tigalari

TIGALARI_FONT = ROOT / "fonts" / "Mallige_Unicode.ttf"

H = 32
MAX_W = 640
CKPT = MODEL_DIR / "ocr.pt"
CHARSET_PATH = MODEL_DIR / "ocr_charset.json"
EXTRA = " 0123456789.,!?;:'\"-()"


# ---------------------------------------------------------------- charset / corpus
def build_corpus_and_charset():
    df = pd.read_csv(DATA_DIR / "parallel.csv")
    texts = pd.concat([df.tcy, df.kn.dropna()]).astype(str).tolist()
    counts = {}
    for t in texts:
        for c in t:
            counts[c] = counts.get(c, 0) + 1
    kn_chars = sorted(c for c, n in counts.items() if KN_START <= ord(c) <= KN_END and n >= 3)
    chars = set(EXTRA) | set(kn_chars) | set(kannada_to_lipi("".join(kn_chars)))
    allowed = set(chars)
    tg_counts = {}
    for t in texts[::3]:
        if all(c in allowed for c in t):
            for c in kannada_to_tigalari(t):
                tg_counts[c] = tg_counts.get(c, 0) + 1
    chars |= {c for c, n in tg_counts.items() if 0x11380 <= ord(c) <= 0x113FF and n >= 3}
    charset = sorted(chars)
    corpus = [t for t in texts if t and all(c in allowed for c in t)]
    # also keep sentences after dropping unsupported characters
    if len(corpus) < len(texts) * 0.7:
        corpus = ["".join(c for c in t if c in allowed) for t in texts]
    return corpus, charset


def preprocess(gray):
    """gray: uint8 image with dark text on light background -> float tensor (1, H, W)."""
    h, w = gray.shape
    nw = max(8, min(MAX_W * 3, int(round(w * H / max(h, 1)))))
    img = cv2.resize(gray, (nw, H), interpolation=cv2.INTER_AREA)
    img = 1.0 - img.astype(np.float32) / 255.0  # ink = high
    return torch.from_numpy(img)[None]


# ---------------------------------------------------------------- synthetic data
class SynthText(IterableDataset):
    def __init__(self, corpus, charset, seed=None, length=None):
        self.corpus, self.charset, self.seed, self.length = corpus, charset, seed, length

    def _setup(self):
        from render import Renderer
        info = torch.utils.data.get_worker_info()
        seed = self.seed if self.seed is not None else random.randrange(1 << 30)
        self.rng = random.Random(seed + (info.id if info else 0))
        self.renderers = [Renderer(FONT_PATH, i) for i in range(6)]
        self.tg_renderer = Renderer(str(TIGALARI_FONT), 0) if TIGALARI_FONT.exists() else None
        self.idx = {c: i + 1 for i, c in enumerate(self.charset)}  # 0 = CTC blank

    def sample_text(self):
        r = self.rng
        words = r.choice(self.corpus).split()
        if not words:
            return "ತುಳು"
        n = r.choice([1, 1, 2, 3, 4, 5, 6])
        st = r.randrange(max(1, len(words) - n + 1))
        text = " ".join(words[st:st + n])[:40].strip()
        if r.random() < 0.08:
            text = str(r.randint(0, 99999)) + " " + text
        p = r.random()
        if p < 0.45 and self.tg_renderer is not None:
            text = kannada_to_tigalari(text)       # real Tulu-Tigalari script
        elif p < 0.7:
            text = kannada_to_lipi(text)           # Malayalam-style Tulu Lipi
        return text or "ತುಳು"

    def make(self, text):
        r = self.rng
        if detect_script(text) == "tigalari":
            ren, size = self.tg_renderer, r.randint(26, 52)
        else:
            ren, size = r.choice(self.renderers), r.randint(22, 44)
        return self.style(ren.render(text, size).astype(np.float32) / 255.0)

    def style(self, ink):
        """ink map (0..1, 1 = ink) -> realistic photo/scan-like image tensor."""
        r = self.rng
        ph, pw = r.randint(2, 10), r.randint(2, 16)
        ink = np.pad(ink, ((ph, r.randint(2, 10)), (pw, r.randint(2, 16))))
        bg = r.uniform(170, 255)
        fg = r.uniform(0, 90)
        img = bg * (1 - ink) + fg * ink
        if r.random() < 0.5:  # paper texture / noise
            img += np.random.normal(0, r.uniform(2, 14), img.shape)
        if r.random() < 0.3:  # lighting gradient
            img += np.linspace(r.uniform(-30, 0), r.uniform(0, 30), img.shape[1])[None]
        img = np.clip(img, 0, 255).astype(np.uint8)
        if r.random() < 0.4:
            k = r.choice([3, 3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        if r.random() < 0.3:  # slight rotation / shear
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), r.uniform(-1.5, 1.5), 1.0)
            M[0, 1] += r.uniform(-0.15, 0.15)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if r.random() < 0.3:  # jpeg artefacts
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(25, 80)])
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        if r.random() < 0.2:  # low resolution
            f = r.uniform(0.4, 0.8)
            img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (img.shape[1], img.shape[0]))
        return preprocess(img)

    def __iter__(self):
        self._setup()
        n = 0
        while self.length is None or n < self.length:
            text = self.sample_text()
            try:
                x = self.make(text)
            except Exception:  # rare OpenCV/render failures: skip the sample
                continue
            if x.shape[-1] > MAX_W:
                continue
            y = [self.idx[c] for c in text if c in self.idx]
            if not y or x.shape[-1] // 2 < 2 * len(y) + 1:
                continue
            n += 1
            yield x, torch.tensor(y), text


def collate(batch):
    xs, ys, texts = zip(*batch)
    W = max(x.shape[-1] for x in xs)
    X = torch.zeros(len(xs), 1, H, W)
    for i, x in enumerate(xs):
        X[i, :, :, :x.shape[-1]] = x
    in_lens = torch.tensor([x.shape[-1] // 2 for x in xs])
    return X, torch.cat(ys), in_lens, torch.tensor([len(y) for y in ys]), list(texts)


# ---------------------------------------------------------------- model
def cbr(i, o, k=3, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, n_classes, hidden=192):
        super().__init__()
        self.cnn = nn.Sequential(
            cbr(1, 48), nn.MaxPool2d(2, 2),                        # 16 x W/2
            cbr(48, 96), nn.MaxPool2d((2, 1)),                      # 8
            cbr(96, 160), cbr(160, 160), nn.MaxPool2d((2, 1)),      # 4
            cbr(160, 224), cbr(224, 224), nn.MaxPool2d((2, 1)),     # 2
            cbr(224, 256, k=(2, 1), p=0),                           # 1
            nn.Dropout(0.1),
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15)
        self.fc = nn.Linear(hidden * 2, n_classes + 1)

    def forward(self, x):  # x: B,1,H,W -> B,T,C log-probs
        f = self.cnn(x).squeeze(2).transpose(1, 2)
        f, _ = self.rnn(f)
        return F.log_softmax(self.fc(f), -1)


def greedy_decode(logp, charset, length=None):
    ids = logp.argmax(-1).tolist()
    if length is not None:
        ids = ids[:length]
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(charset[i - 1])
        prev = i
    return "".join(out)


def cer(pred, ref):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(pred, ref) / max(1, len(ref))


# ---------------------------------------------------------------- training
def train(minutes, threads, batch_size, workers, resume):
    torch.set_num_threads(threads)
    corpus, charset = build_corpus_and_charset()
    CHARSET_PATH.write_text(json.dumps(charset, ensure_ascii=False), encoding="utf-8")
    print(f"corpus lines {len(corpus)}, charset {len(charset)}")
    val = list(SynthText(corpus, charset, seed=1234, length=300))
    val = sorted(val, key=lambda v: v[0].shape[-1])
    train_dl = DataLoader(SynthText(corpus, charset), batch_size=batch_size, collate_fn=collate,
                          num_workers=workers, persistent_workers=workers > 0)
    model = CRNN(len(charset))
    if resume and CKPT.exists():
        # load every layer whose shape still matches (the output layer changes when the charset grows)
        old = torch.load(CKPT, map_location="cpu")["model"]
        own = model.state_dict()
        keep = {k: v for k, v in old.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"resumed {len(keep)}/{len(own)} tensors from checkpoint")
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    deadline = t0 + minutes * 60
    best, step = 9.9, 0
    for X, Y, il, tl, _ in train_dl:
        frac = min(1.0, (time.time() - t0) / (deadline - t0))
        lr = 1e-3 * min(1, (step + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        logp = model(X)
        loss = ctc(logp.transpose(0, 1), Y, il, tl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step} ctc {loss.item():.3f} lr {lr:.1e} {(time.time() - t0) / 60:.1f}min", flush=True)
        done = time.time() >= deadline
        if step % 400 == 0 or done:
            c = validate(model, val, charset)
            print(f"  val CER {c:.3f}", flush=True)
            if c < best:
                best = c
                torch.save({"model": model.state_dict(), "n_classes": len(charset), "charset": charset,
                            "cer": c, "step": step}, CKPT)
                print("  saved checkpoint", flush=True)
        if done:
            break
    print(f"done. best CER {best:.3f}")


def validate(model, val, charset, show=3):
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(val), 32):
            X, _, il, _, texts = collate(val[i:i + 32])
            logp = model(X)
            for j, t in enumerate(texts):
                p = greedy_decode(logp[j], charset, il[j].item())
                errs.append(cer(p, t))
                if len(errs) <= show:
                    print(f"    {t}  ->  {p}")
    model.train()
    return sum(errs) / len(errs)


# ---------------------------------------------------------------- inference service
def segment_lines(gray):
    """Split a page/photo into text-line crops (dark text on light background)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows = (bw > 0).sum(1)
    thr = max(1, 0.01 * bw.shape[1])
    on = rows > thr
    lines, start = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= 6:
                lines.append([start, y])
            start = None
    # merge lines separated by tiny gaps (vowel signs / subscripts above/below)
    merged = []
    for l in lines:
        if merged and l[0] - merged[-1][1] < 0.25 * (l[1] - l[0]) and (l[1] - l[0]) < 0.6 * (merged[-1][1] - merged[-1][0]):
            merged[-1][1] = l[1]
        elif merged and (merged[-1][1] - merged[-1][0]) < 0.4 * (l[1] - l[0]) and l[0] - merged[-1][1] < 0.25 * (l[1] - l[0]):
            merged[-1][1] = l[1]
        else:
            merged.append(l)
    crops = []
    for y0, y1 in merged:
        cols = np.nonzero(bw[y0:y1].sum(0))[0]
        if len(cols) == 0:
            continue
        pad = max(2, (y1 - y0) // 6)
        ya, yb = max(0, y0 - pad), min(gray.shape[0], y1 + pad)
        xa, xb = max(0, cols[0] - pad), min(gray.shape[1], cols[-1] + pad + 1)
        crops.append(gray[ya:yb, xa:xb])
    return crops


class OCR:
    def __init__(self):
        self.model = None
        self.info = None
        if not CKPT.exists():
            return
        try:
            ck = torch.load(CKPT, map_location="cpu")
            self.charset = ck.get("charset") or json.loads(CHARSET_PATH.read_text(encoding="utf-8"))
            model = CRNN(ck["n_classes"])
            model.load_state_dict(ck["model"])
            model.eval()
            self.model = model
            self.info = {"cer": round(ck["cer"], 3), "step": ck["step"],
                         "tigalari": any(0x11380 <= ord(c) <= 0x113FF for c in self.charset)}
        except Exception as e:  # e.g. checkpoint and charset from different training runs
            print(f"OCR model not loaded: {e}")

    def recognize(self, image_bytes):
        if self.model is None:
            return {"error": "OCR model not trained yet. Run: python ocr.py --minutes 60"}
        arr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            return {"error": "could not read image"}
        if arr.mean() < 110:  # light text on dark background
            arr = 255 - arr
        scale = 1.0
        if max(arr.shape) > 2400:
            scale = 2400 / max(arr.shape)
            arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        crops = segment_lines(arr) or [arr]
        lines = []
        with torch.no_grad():
            for c in crops:
                x = preprocess(c)
                if x.shape[-1] < 8:
                    continue
                logp = self.model(x[None])[0]
                conf = logp.exp().max(-1).values.mean().item()
                lines.append({"text": greedy_decode(logp, self.charset), "confidence": round(conf, 3)})
        text = "\n".join(l["text"] for l in lines if l["text"].strip())
        script = detect_script(text)
        kn = "\n".join(to_kannada(t) for t in text.split("\n"))
        return {"lines": lines, "text": text, "script": script, **all_scripts(kn)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    train(a.minutes, a.threads, a.batch, a.workers, a.resume)
