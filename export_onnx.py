"""Export the trained models to ONNX so the website can run them in the browser.

    python export_onnx.py          -> web_models/translator_encoder.onnx, translator_decoder.onnx, ocr.onnx

The translator is split into an encoder and a decoder; the browser runs the beam search.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from translator import Seq2Seq, CKPT_PATH
from ocr import CRNN, CKPT as OCR_CKPT, CHARSET_PATH

OUT = Path(__file__).resolve().parent / "web_models"


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src):                       # (1, S) int64, no padding
        return self.m.tf.encoder(self.m.embed(src))


class Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tgt, mem):                  # (B, T) int64, (B, S, d) -> (B, V) log-probs of the next token
        T = tgt.size(1)
        causal = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.m.tf.decoder(self.m.embed(tgt), mem, tgt_mask=causal, tgt_is_causal=False)
        return F.log_softmax(self.m.out(h[:, -1]), -1)


def export(module, args, path, names_in, names_out, dyn):
    """dyn: {input name: {axis: dim name}} -> dynamic shapes for the torch.export based exporter."""
    dims = {}
    shapes = []
    for n in names_in:
        spec = {}
        for ax, dn in dyn.get(n, {}).items():
            dims.setdefault(dn, torch.export.Dim(dn, min=1, max=4096))
            spec[ax] = dims[dn]
        shapes.append(spec)
    prog = torch.onnx.export(module, args, input_names=names_in, output_names=names_out,
                             dynamic_shapes=tuple(shapes), opset_version=18, dynamo=True, external_data=False)
    prog.save(str(path), external_data=False)
    print("wrote", path, f"{path.stat().st_size / 1e6:.1f} MB")


def main():
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    OUT.mkdir(exist_ok=True)

    ck = torch.load(CKPT_PATH, map_location="cpu")
    m = Seq2Seq(**ck["cfg"])
    m.load_state_dict(ck["model"])
    m.eval()
    src = torch.tensor([[6, 10, 20, 30, 40, 50, 2]])
    with torch.no_grad():
        mem = Encoder(m)(src)
    export(Encoder(m), (src,), OUT / "translator_encoder.onnx", ["src"], ["mem"], {"src": {1: "S"}})
    tgt = torch.tensor([[1, 50, 60, 61], [1, 70, 80, 81], [1, 9, 9, 9]])
    export(Decoder(m), (tgt, mem.expand(3, -1, -1).contiguous()), OUT / "translator_decoder.onnx", ["tgt", "mem"], ["logp"],
           {"tgt": {0: "B", 1: "T"}, "mem": {0: "B", 1: "S"}})

    ck = torch.load(OCR_CKPT, map_location="cpu")
    charset = ck.get("charset") or json.loads(CHARSET_PATH.read_text(encoding="utf-8"))
    o = CRNN(ck["n_classes"])
    o.load_state_dict(ck["model"])
    o.eval()
    # the LSTM does not go through torch.export; the TorchScript exporter handles a dynamic width fine here
    path = OUT / "ocr.onnx"
    torch.onnx.export(o, (torch.rand(1, 1, 32, 200),), str(path), input_names=["image"], output_names=["logp"],
                      dynamic_axes={"image": {3: "W"}, "logp": {1: "T"}}, opset_version=17, dynamo=False)
    print("wrote", path, f"{path.stat().st_size / 1e6:.1f} MB")
    (OUT / "ocr_charset.json").write_text(json.dumps(charset, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
