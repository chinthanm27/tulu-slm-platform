"""Build models/tulu_chars.json, the letter model romanize.py uses to read Tulu typed in English letters.

    python build_charlm.py

Counts letter sequences over the Tulu and English words in data/parallel.csv (private: only counts of 4-letter
sequences seen at least 3 times are saved, never words or sentences), plus the Tulu words on the
website itself and in corrections.csv, which are weighted up because the corpus misses many everyday words.
"""
import csv
import json
import re

import pandas as pd

import romanize as R
from common import DATA_DIR, ROOT

KN_WORD = re.compile(r"[ಀ-೿]+")


def main():
    df = pd.read_csv(DATA_DIR / "parallel.csv")
    words = [w for t in df.tcy.dropna().astype(str) for w in KN_WORD.findall(t)]
    extra = KN_WORD.findall((ROOT / "static" / "index.html").read_text(encoding="utf-8"))
    if (ROOT / "corrections.csv").exists():
        with open(ROOT / "corrections.csv", encoding="utf-8", newline="") as f:
            extra += [w for r in csv.DictReader(f) for v in r.values() for w in KN_WORD.findall(v or "")]
    words += extra * 30
    en_words = [w.lower() for t in df.en.dropna().astype(str) for w in re.findall(r"[A-Za-z]+", t)]
    lms = {"kn": R.build_charlm(words, min_count=3),
           "tl": R.build_charlm([R.kannada_to_latin(w) for w in words], min_count=3),
           "en": R.build_charlm(en_words, min_count=3)}
    R.CHARLM_PATH.write_text(json.dumps(lms, ensure_ascii=False, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"{len(set(extra))} website words; {sum(len(v) for m in lms.values() for v in m.values())} entries, "
          f"{R.CHARLM_PATH.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
