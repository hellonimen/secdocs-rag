"""FastAPI wrapper: POST /ask {"question": "..."} -> answer, sources, flags.

Run:  uvicorn secrag.api:app --reload    then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from secrag.graph import build_graph
from secrag.ingest import load_docs
from secrag.retriever import HybridRetriever

DOCS_DIR = os.getenv("SECRAG_DOCS", str(Path(__file__).resolve().parents[2] / "docs"))

app = FastAPI(title="secdocs-rag", description="RAG assistant for web security notes")
graph = build_graph(HybridRetriever(load_docs(DOCS_DIR)))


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


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
