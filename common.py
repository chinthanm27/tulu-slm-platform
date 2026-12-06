"""Shared paths and script utilities for the Tulu platform."""
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Where the raw datasets live (override with TULU_RAW_DIR).
RAW_DIR = Path(os.environ.get("TULU_RAW_DIR", Path.home() / "Downloads"))

FONT_PATH = os.environ.get("TULU_FONT", r"C:/Windows/Fonts/Nirmala.ttc")

KN_START, KN_END = 0x0C80, 0x0CFF   # Kannada block (Tulu is commonly written in it)
ML_START, ML_END = 0x0D00, 0x0D7F   # Malayalam block (used here as Tulu Lipi / Tigalari stand-in)
OFFSET = ML_START - KN_START


def kannada_to_lipi(text: str) -> str:
    """Kannada-script Tulu -> Tulu Lipi (same mapping your dataset's Tulu_Lipi column uses)."""
    return "".join(chr(ord(c) + OFFSET) if KN_START <= ord(c) <= KN_END else c for c in text)


def lipi_to_kannada(text: str) -> str:
    return "".join(chr(ord(c) - OFFSET) if ML_START <= ord(c) <= ML_END else c for c in text)


def detect_script(text: str) -> str:
    kn = sum(KN_START <= ord(c) <= KN_END for c in text)
    ml = sum(ML_START <= ord(c) <= ML_END for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    tg = sum(0x11380 <= ord(c) <= 0x113FF for c in text)
    best = max((kn, "kannada"), (ml, "lipi"), (tg, "tigalari"), (lat, "latin"))
    return best[1] if best[0] > 0 else "unknown"


def to_kannada(text: str) -> str:
    """Any Tulu script (Kannada, Malayalam-style lipi, Tigalari) -> Kannada script."""
    from tigalari import tigalari_to_kannada
    sc = detect_script(text)
    if sc == "lipi":
        return lipi_to_kannada(text)
    if sc == "tigalari":
        return tigalari_to_kannada(text)
    return text


def all_scripts(kannada_text: str) -> dict:
    from tigalari import kannada_to_tigalari
    return {"kannada_script": kannada_text, "tulu_lipi": kannada_to_lipi(kannada_text),
            "tigalari": kannada_to_tigalari(kannada_text)}


_ws = re.compile(r"\s+")


def clean(text) -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    s = s.strip().strip('"').strip()
    return _ws.sub(" ", s)


def norm_key(text: str) -> str:
    """Key used for translation-memory lookups."""
    return re.sub(r"[^\w\s]", "", clean(text).lower()).strip()
