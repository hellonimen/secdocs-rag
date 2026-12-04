"""FastAPI wrapper: POST /ask {"question": "..."} -> answer, sources, flags;
POST /extract (form: text or file) -> validated JSON finding.

Run:  uvicorn secrag.api:app --reload    then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from secrag.extract import extract_file, extract_text
from secrag.graph import build_graph
from secrag.ocr import TesseractNotFoundError
from secrag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = os.getenv("SECRAG_DOCS", str(ROOT / "docs"))
INDEX_DIR = os.getenv("SECRAG_INDEX", str(ROOT / ".index"))

app = FastAPI(title="secdocs-rag", description="RAG assistant for web security notes")
graph = build_graph(HybridRetriever.from_folder(DOCS_DIR, index_dir=INDEX_DIR))


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Ask) -> dict:
    result = graph.invoke({"question": body.question})
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "refused": result.get("refused", False),
        "flags": result.get("flags", []),
    }


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
UPLOAD_SUFFIXES = {".md", ".txt", ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@app.post("/extract")
async def extract(text: str | None = Form(None), file: UploadFile | None = File(None)) -> dict:
    """Send a form with either `text` or an uploaded `file` (.md, .txt, .pdf, or a scanned
    .png/.jpg/.tif). Returns the extracted fields, validation errors, how the text was read
    ("text" or "ocr"), the OCR confidence and any review warnings."""
    if file is not None:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            raise HTTPException(415, "Upload a .md, .txt, .pdf, .png, .jpg or .tif file.")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large (max 10 MB).")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            try:
                result = extract_file(path)
            except TesseractNotFoundError as e:
                raise HTTPException(503, str(e)) from e
        result.source = file.filename or result.source
    elif text and text.strip():
        result = extract_text(text)
    else:
        raise HTTPException(422, "Provide either text or a file.")
    return result.model_dump()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
