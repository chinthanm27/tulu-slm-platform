# Tulu SLM Platform

A local web platform for Tulu (ತುಳು · 𑎡𑎻𑎳𑎻): translation, text recognition and script conversion,
including the real **Tulu-Tigalari script** (Unicode 16.0).

| Feature | How it works |
|---|---|
| **Translator**: English, Kannada, Tulu (Kannada script), Tulu Lipi (Tigalari) | Small encoder-decoder Transformer (~7.6M params) trained from scratch on ~30k English/Kannada/Tulu sentence pairs, plus a translation memory and your own corrections |
| **Tulu in English letters** | Type "encha ullar" and it is read as ಎಂಚ ಉಲ್ಲರ್ before translating (`romanize.py`; letter model `models/tulu_chars.json`, rebuilt with `python build_charlm.py`) |
| **Corrections** | Click ✎ on a translation, fix it, save. Saved fixes (`corrections.csv`) always win over the model, in both directions |
| **Text recognition (OCR)** | CRNN + CTC model that reads printed Tulu in **Tigalari**, Kannada script and Malayalam-style Tulu Lipi (2.9% character error rate on synthetic test images) |
| **Script converter** | Kannada script ⇄ Tigalari ⇄ Malayalam-style Tulu Lipi |
| **Ask** | Ask any question; Claude (`claude-opus-5-5`, in `ask.py`) answers in English and Tulu, and `tigalari.py` shows the Tulu in Tigalari. Needs an Anthropic API key, and runs only with `app.py` |

## Run it
```
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:8000   (Windows: double-click run.bat)
```
The trained models are in `models/`, so the app works straight after cloning.

The **Ask** tab needs an Anthropic API key (paid, billed per question) on the computer running `app.py`:
```
set ANTHROPIC_API_KEY=sk-ant-...     (get one at https://console.anthropic.com)
python app.py
```
The key stays on the server. It is never sent to the browser or put in `docs/`, so the free GitHub Pages
site shows the Ask tab but explains that it needs the server.

## Free public website (GitHub Pages)
The `docs/` folder is a complete copy of the site that needs no server: the translator and text
recognition run in the visitor's browser (ONNX Runtime Web), with the same results as `app.py`.
After retraining, rebuild it:
```
python export_onnx.py    # models -> web_models/*.onnx
python build_site.py     # -> docs/
```
To publish: repository Settings → Pages → Deploy from a branch → `main` / `/docs`.

## The dataset is private
The training data (`data/`) is **not** in this repository. Without it, the app still translates
with the trained model and `corrections.csv`, converts scripts and runs OCR. Only the exact-match
translation memory is missing.

To retrain with your own data, put the spreadsheets in a folder and run:
```
set TULU_RAW_DIR=C:\path\to\your\spreadsheets
python prepare_data.py               # builds data/parallel.csv, train/val split, dictionary
python translator.py --minutes 60    # add --resume to continue from models/translator.pt
python ocr.py --minutes 45 --resume
python ocr_handwriting.py --minutes 30   # handwritten Tigalari letters, from data/handwriting/tulu_alphabet.csv
python build_charlm.py                  # letter model for Tulu typed in English letters
```
Run the two trainers one at a time; together they need more than 16 GB of RAM.

## Tigalari script
`tigalari.py` converts Kannada-script Tulu to Tulu-Tigalari (U+11380–U+113FF):
- Letters and vowel signs are matched by Unicode character name.
- ್ before a consonant becomes the **conjoiner** (U+113D0), so the font builds conjuncts. ರ್ before a consonant becomes the repha.
- A word-final ್ becomes the **looped virama** (U+113CF) after ಕ ಗ ಟ ಣ ತ ದ ನ ಮ ಹ ಭ ಳ ರ, and the plain virama (U+113CE) after other consonants.
- Tigalari has one letter each for e/ē and o/ō. When converting back, words are restored from a word list built from the corpus; otherwise the short vowel is used.

Text is displayed with the **Mallige Unicode** font by Prahlad Prasad Tantry
([TantryTuluFonts/Mallige_unicode](https://github.com/TantryTuluFonts/Mallige_unicode)), included in `fonts/`
under the SIL Open Font License 1.1 (`fonts/OFL.txt`).

## API
| Method | Path | Body / query |
|---|---|---|
| POST | `/api/translate` | `{"text": "...", "src": "en|kn|tcy|auto", "tgt": "en|kn|tcy"}` (response has `kannada_script`, `tigalari`, `tulu_lipi` for Tulu) |
| POST | `/api/correct` | `{"src": "en", "src_text": "Hello", "tgt": "tcy", "translation": "ಸೊಲ್ಮೆಲು"}` |
| POST | `/api/ocr` | multipart `file` (image) |
| POST | `/api/convert` | `{"text": "...", "to": "all|kannada|tigalari|lipi"}` |
| GET | `/api/status` · POST `/api/reload` | |

## Limits
- Much of the training data is machine-translated fiction, so the translator makes mistakes on everyday phrases. Use ✎ corrections, or add conversational sentence pairs and retrain.
- OCR is trained on computer-rendered text (Nirmala UI, Mallige Unicode) and on one hand-drawn Tigalari alphabet chart (one drawing per letter), so it reads clear, large handwritten Tigalari letters but not everyone's handwriting or old manuscripts.
