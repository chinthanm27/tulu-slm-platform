"""Merge the raw Tulu datasets into clean training files.

Outputs (in data/):
  parallel.csv    en, kn, tcy   (tcy = Tulu in Kannada script; Tulu Lipi is derived from it)
  dictionary.csv  en, kn, tcy, pronunciation
  train.csv / val.csv  split of parallel.csv
"""
import pandas as pd

from common import DATA_DIR, RAW_DIR, clean, lipi_to_kannada, detect_script

SOURCES = [
    # (file, english col, kannada col, tulu col)
    ("tulu llm 2/tulu lipi (1).csv", "Sentence", "Sentence_Kannada", "Tulu"),
    ("tulu_lipi_final.xlsx", "english sentence", "Kannada", "Tulu"),
    ("output3_kannada_tulu_final_four_columns.xlsx", "Sentence", "Sentence_Kannada", "Tulu"),
    ("tulu llm 2/output3_kannada_tulu_3.xlsx", None, None, None),  # auto-detected columns
]
DICT_FILES = ["Tulu_Kannada_English_clean.xlsx", "Tulu_Kannada_English_500plus.xlsx",
              "Tulu_Kannada_English_unique500.xlsx"]


def read_any(path):
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)


def guess_cols(df):
    cols = list(df.columns)
    if len(cols) < 3:
        return None
    return cols[0], cols[1], cols[2]


def load_parallel():
    frames = []
    for fname, en, kn, tcy in SOURCES:
        p = RAW_DIR / fname
        if not p.exists():
            print(f"  skip (missing): {p}")
            continue
        df = read_any(p)
        if en is None:
            g = guess_cols(df)
            if not g:
                continue
            en, kn, tcy = g
        if not {en, kn, tcy} <= set(df.columns):
            print(f"  skip (columns {list(df.columns)}): {p.name}")
            continue
        part = pd.DataFrame({"en": df[en], "kn": df[kn], "tcy": df[tcy]})
        print(f"  {p.name}: {len(part)} rows")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    for c in df.columns:
        df[c] = df[c].map(clean)
    # Tulu column sometimes holds Tulu Lipi -> normalise to Kannada script
    df["tcy"] = df["tcy"].map(lambda s: lipi_to_kannada(s) if detect_script(s) == "lipi" else s)
    df = df[(df.en.str.len() > 0) & (df.tcy.str.len() > 0)]
    df = df[df.tcy.map(detect_script) == "kannada"]          # must actually contain Tulu text
    df = df[(df.en.str.len() < 300) & (df.tcy.str.len() < 300)]
    df = df[df.en.str.lower() != df.tcy.str.lower()]
    df = df.drop_duplicates(subset=["en", "tcy"]).reset_index(drop=True)
    return df


def load_dictionary():
    frames = []
    for f in DICT_FILES:
        p = RAW_DIR / f
        if p.exists():
            d = pd.read_excel(p)
            d.columns = [c.strip().lower() for c in d.columns]
            if {"english", "kannada", "tulu"} <= set(d.columns):
                frames.append(pd.DataFrame({
                    "en": d["english"], "kn": d["kannada"], "tcy": d["tulu"],
                    "pronunciation": d.get("pronunciation", ""),
                }))
    if not frames:
        return pd.DataFrame(columns=["en", "kn", "tcy", "pronunciation"])
    d = pd.concat(frames, ignore_index=True)
    for c in d.columns:
        d[c] = d[c].map(clean)
    d["en"] = d["en"].str.replace(r"\s*\d+$", "", regex=True)  # "Mother 24" -> "Mother"
    return d[d.en.str.len() > 0].drop_duplicates(subset=["en", "tcy"]).reset_index(drop=True)


def main():
    print(f"Reading raw data from {RAW_DIR}")
    par = load_parallel()
    dic = load_dictionary()
    # dictionary entries are also useful short training pairs
    par = pd.concat([par, dic[["en", "kn", "tcy"]]], ignore_index=True).drop_duplicates(subset=["en", "tcy"])
    par = par.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_val = min(1000, max(50, len(par) // 30))
    par.to_csv(DATA_DIR / "parallel.csv", index=False, encoding="utf-8")
    par.iloc[n_val:].to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
    par.iloc[:n_val].to_csv(DATA_DIR / "val.csv", index=False, encoding="utf-8")
    dic.to_csv(DATA_DIR / "dictionary.csv", index=False, encoding="utf-8")
    print(f"parallel pairs: {len(par)}  (train {len(par) - n_val}, val {n_val})")
    print(f"dictionary words: {len(dic)}")


if __name__ == "__main__":
    main()
