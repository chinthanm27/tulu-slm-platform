"""Build the free, server-less website into docs/ (served by GitHub Pages).

    python export_onnx.py     # once, after training: models -> web_models/*.onnx
    python build_site.py      # -> docs/

The page is static/index.html; web/engine.js answers its /api/... calls in the browser.
Only models, the tokenizer, your corrections, fonts and photos are copied: never anything from data/.
"""
import csv
import json
import shutil
from pathlib import Path

import tigalari

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True)

    # page: absolute server paths -> relative (the site lives under /<repo>/), plus the browser engine
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"static/').replace('url("/fonts/', 'url("fonts/')
    html = html.replace("<script>\n", '<script src="engine.js"></script>\n<script>\n', 1)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(ROOT / "web" / "engine.js", OUT / "engine.js")
    shutil.copytree(ROOT / "static" / "img", OUT / "static" / "img")
    shutil.copytree(ROOT / "fonts", OUT / "fonts")
    (OUT / ".nojekyll").write_text("")

    # models
    for f in ("translator_encoder.onnx", "translator_decoder.onnx", "ocr.onnx", "ocr_charset.json"):
        shutil.copy2(ROOT / "web_models" / f, OUT / "models" / f)
    shutil.copy2(ROOT / "models" / "translator_tokenizer.json", OUT / "models" / "translator_tokenizer.json")
    shutil.copy2(ROOT / "models" / "tulu_chars.json", OUT / "models" / "tulu_chars.json")  # letter counts only
    shutil.copy2(ROOT / "models" / "english_words.json", OUT / "models" / "english_words.json")  # common English words, no names
    rows = []
    if (ROOT / "corrections.csv").exists():
        with open(ROOT / "corrections.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    (OUT / "models" / "corrections.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    # Tigalari tables, straight from tigalari.py so the browser converts exactly like the server
    scripts = {"k2t": sorted(tigalari._K2T.items()), "t2k": sorted(tigalari._T2K.items()),
               "kn_cons": sorted(tigalari._KN_CONS), "surya": sorted(tigalari._SURYA)}
    (OUT / "models" / "scripts.json").write_text(json.dumps(scripts), encoding="utf-8")

    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    assert not any("data" in p.parts for p in OUT.rglob("*")), "dataset files must never be published"
    print(f"built {OUT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
