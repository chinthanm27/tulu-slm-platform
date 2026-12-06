"""Tulu SLM platform web server.

Run:  python app.py      then open http://127.0.0.1:8000
"""
import os
import threading

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from common import ROOT, detect_script, to_kannada, all_scripts

# TULU_PUBLIC=1 (set in the Dockerfile) locks the site for public hosting:
# corrections and model reloads are disabled so visitors cannot change anything.
PUBLIC = os.environ.get("TULU_PUBLIC") == "1"

app = FastAPI(title="Tulu SLM Platform")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/fonts", StaticFiles(directory=ROOT / "fonts"), name="fonts")

_lock = threading.Lock()
_services = {}


def services(reload=False):
    with _lock:
        if reload or not _services:
            from translator import Translator
            from ocr import OCR
            _services["tr"] = Translator()
            _services["ocr"] = OCR()
        return _services["tr"], _services["ocr"]


class TranslateReq(BaseModel):
    text: str
    src: str = "en"
    tgt: str = "tcy"


class ConvertReq(BaseModel):
    text: str
    to: str = "all"  # all | kannada | lipi | tigalari


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    tr, ocr = services()
    return {
        "public": PUBLIC,
        "translator": tr.model_info,
        "ocr": ocr.info,
    }


@app.post("/api/reload")
def reload():
    if PUBLIC:
        raise HTTPException(403, "disabled on the public site")
    services(reload=True)
    return status()


@app.post("/api/translate")
def translate(req: TranslateReq):
    if req.src not in ("auto", "en", "kn", "tcy") or req.tgt not in ("en", "kn", "tcy"):
        raise HTTPException(400, "language must be en, kn or tcy")
    if len(req.text) > 3000:
        raise HTTPException(400, "text too long (max 3000 characters)")
    tr, _ = services()
    return tr.translate(req.text, req.src, req.tgt)


class CorrectionReq(BaseModel):
    src: str
    src_text: str
    tgt: str
    translation: str


@app.post("/api/correct")
def correct(req: CorrectionReq):
    if PUBLIC:
        raise HTTPException(403, "corrections are disabled on the public site")
    if req.src not in ("en", "kn", "tcy") or req.tgt not in ("en", "kn", "tcy") or req.src == req.tgt:
        raise HTTPException(400, "language must be en, kn or tcy")
    if len(req.src_text) > 1000 or len(req.translation) > 1000:
        raise HTTPException(400, "text too long")
    tr, _ = services()
    try:
        tr.add_correction(req.src, req.src_text, req.tgt, req.translation)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(400, "image too large (max 15 MB)")
    _, ocr = services()
    return ocr.recognize(data)


@app.post("/api/convert")
def convert(req: ConvertReq):
    if len(req.text) > 20000:
        raise HTTPException(400, "text too long")
    scripts = all_scripts(to_kannada(req.text))
    res = {"detected": detect_script(req.text), **scripts}
    key = {"kannada": "kannada_script", "lipi": "tulu_lipi", "tigalari": "tigalari"}.get(req.to)
    if key:
        res["text"] = scripts[key]
    return res


class AskReq(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/api/ask")
def ask_endpoint(req: AskReq):
    from ask import ask, AskError
    if not req.question.strip():
        raise HTTPException(400, "type a question")
    if len(req.question) > 1000:
        raise HTTPException(400, "question too long (max 1000 characters)")
    try:
        return ask(req.question, req.history[-6:])
    except AskError as e:
        raise HTTPException(e.status, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
