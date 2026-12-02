"""Hybrid retrieval: BM25 keyword search + FAISS vector search, fused with RRF."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from secrag.ingest import Chunk, load_docs
from secrag.vectorstore import FaissVectorStore, chunks_fingerprint, folder_fingerprint

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it of on or should so that "
    "the their them then this to was what when where which who why will with you your my me".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus common stopwords (they add noise to both BM25 and hashing)."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class HashEmbedder:
    """Offline embedder (hashing trick over words and word pairs). No API key needed.

    Good enough for tests and demos; swap in OpenAIEmbedder for real semantic search.
    """

    relevance_threshold = 0.1  # hashed vectors give lower cosine scores than real embeddings

    def __init__(self, dim: int = 4096):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            for feat in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    """Real semantic embeddings via the OpenAI API (needs OPENAI_API_KEY)."""

    relevance_threshold = 0.3

    def __init__(self, model: str = "text-embedding-3-small"):
        from langchain_openai import OpenAIEmbeddings

        self.model = model
        self._emb = OpenAIEmbeddings(model=model)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(self._emb.embed_documents(texts), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def default_embedder():
    return OpenAIEmbedder() if os.getenv("OPENAI_API_KEY") else HashEmbedder()


class HybridRetriever:
    """BM25 catches exact terms (e.g. 'HSTS'); vectors catch meaning ('stop clickjacking').

    The vector side lives in a FAISS index (see vectorstore.py). Reciprocal Rank Fusion (RRF)
    merges the two ranked lists: score = sum(1 / (k + rank)). It needs no score
    normalisation, which is why it's a common default for hybrid search.

    Pass `index_dir` to persist the FAISS index to disk and reuse it on the next start.
    """

    def __init__(self, chunks: list[Chunk], embedder=None, rrf_k: int = 60,
                 index_dir: str | Path | None = None, docs_fingerprint: str | None = None):
        self.embedder = embedder or default_embedder()
        self.rrf_k = rrf_k
        self.rebuilt = True
        if index_dir is None:
            self.store = FaissVectorStore.build(chunks, self.embedder)
        else:
            fp = docs_fingerprint or chunks_fingerprint(chunks)
            self.store, self.rebuilt = FaissVectorStore.load_or_build(chunks, self.embedder, index_dir, fp)
        self.chunks = self.store.chunks
        self.bm25 = BM25Okapi([tokenize(c.heading + " " + c.text) for c in self.chunks])

    @classmethod
    def from_folder(cls, folder: str | Path, embedder=None, index_dir: str | Path | None = None, **kw):
        """Load a docs folder; with index_dir, rebuild the index only if the folder changed."""
        fp = folder_fingerprint(folder) if index_dir is not None else None
        return cls(load_docs(folder), embedder=embedder, index_dir=index_dir, docs_fingerprint=fp, **kw)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        n = len(self.chunks)
        bm25_scores = self.bm25.get_scores(tokenize(query))
        # FAISS ranks every chunk by cosine similarity (exact search over a small index).
        cos, ids = self.store.search(self.embedder.embed([query])[0])
        vec_scores = np.zeros(n)
        vec_scores[ids] = cos
        bm25_rank = np.argsort(-bm25_scores)

        fused = np.zeros(n)
        for rank, idx in enumerate(bm25_rank):
            if bm25_scores[idx] > 0:  # ignore docs with zero keyword overlap
                fused[idx] += 1 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(ids):
            fused[idx] += 1 / (self.rrf_k + rank + 1)

        top = np.argsort(-fused)[:k]
        # Return cosine similarity alongside each chunk so the graph can grade relevance.
        return [(self.chunks[i], float(vec_scores[i])) for i in top]
