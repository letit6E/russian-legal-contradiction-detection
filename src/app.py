"""
Веб-сервис поиска юридических противоречий (FastAPI + HTML).

Запуск:
    SOY_SKIP_SSL_VERIFY=1 uvicorn app:app --host 0.0.0.0 --port 8000 --app-dir src
    # или из корня проекта:
    SOY_SKIP_SSL_VERIFY=1 python src/app.py

Модели грузятся один раз при старте (~30-40 с с кэшем эмбеддингов).
LLM-стадия доступна только если задан SOY_TOKEN (корпоративный прокси Eliza).
"""

import os
import re
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from pipeline import LegalContradictionPipeline, _split_blocks, parse_docx

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm_available = bool(os.environ.get("SOY_TOKEN"))
    print("[app] Инициализация пайплайна (модели грузятся один раз)...")
    STATE["pipe"] = LegalContradictionPipeline(
        use_reranker=True, use_nli=False, use_llm=llm_available
    )
    STATE["llm_available"] = llm_available
    print(f"[app] Готово. LLM доступна: {llm_available}")
    yield
    STATE.clear()


app = FastAPI(title="Поиск юридических противоречий", lifespan=lifespan)


class FragmentRequest(BaseModel):
    text: str
    use_llm: bool = False
    top_k: int = 5


def _norm_view(n):
    return {
        "doc": n["doc"], "article": n["article"], "part": n["part"],
        "score": round(n["score"], 4),
        "preview": n["text"][:280],
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    return {"llm_available": STATE.get("llm_available", False)}


@app.post("/api/analyze-fragment")
def analyze_fragment(req: FragmentRequest):
    pipe = STATE["pipe"]
    use_llm = req.use_llm and STATE.get("llm_available", False)
    res = pipe.detect(req.text, top_k=req.top_k, use_llm=use_llm)
    cite = res.get("cited")
    out = {
        "mode": "fragment",
        "cited": (f"ч.{cite['part']} ст.{cite['article']}" if cite and cite.get("part")
                  else (f"ст.{cite['article']}" if cite else None)),
        "flag": res.get("flag"),
        "citation_match": res.get("citation_match"),
        "retrieved": [_norm_view(n) for n in res.get("retrieved", [])],
        "llm": res.get("llm"),
    }
    return JSONResponse(out)


@app.post("/api/analyze-file")
async def analyze_file(file: UploadFile = File(...), use_llm: str = Form("false")):
    pipe = STATE["pipe"]
    use_llm_b = (use_llm.lower() == "true") and STATE.get("llm_available", False)

    suffix = Path(file.filename or "ruling.docx").suffix or ".docx"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        blocks = dict(_split_blocks(parse_docx(tmp_path)))
    finally:
        os.unlink(tmp_path)

    deed = blocks.get("ustanovil") or blocks.get("postanovil") or ""
    verdict = blocks.get("postanovil") or blocks.get("ustanovil") or ""
    if not deed:
        return JSONResponse({"error": "Не удалось извлечь текст из документа"}, status_code=400)

    res = pipe.detect_ruling(deed, verdict, top_k=5, use_llm=use_llm_b)
    cite = res.get("cited")
    out = {
        "mode": "ruling",
        "filename": file.filename,
        "deed_preview": deed[:400],
        "verdict_preview": verdict[:400],
        "cited": (f"ч.{cite['part']} ст.{cite['article']}" if cite else None),
        "part_exists": res.get("part_exists"),
        "flag": res.get("flag"),
        "reason": res.get("reason"),
        "source": res.get("source"),
        "retrieved": [_norm_view(n) for n in res.get("retrieved", [])],
        "llm": res.get("llm"),
    }
    return JSONResponse(out)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
