"""FAISS vector store with on-disk persistence.

Vectors are L2-normalised before they go into a `faiss.IndexFlatIP`, so the inner product
FAISS computes is exactly the cosine similarity. "Flat" means exact (brute-force) search:
for a knowledge base of a few thousand chunks that is fast and gives the same answers as
the in-memory NumPy version did. For millions of vectors you would switch to an
approximate index (IVF or HNSW) behind the same class.

The index and the chunk metadata are saved to a folder (default `.index/`) together with a
fingerprint of the documents and the embedder. On the next start the store is loaded from
disk if the fingerprint still matches, and rebuilt automatically if the docs or the
embedder changed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from secrag.ingest import SUPPORTED_SUFFIXES, Chunk

INDEX_FILE = "faiss.index"
META_FILE = "meta.json"


def folder_fingerprint(folder: str | Path) -> str:
    """SHA-256 over the names and bytes of every supported document in a folder."""
    h = hashlib.sha256()
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            h.update(path.name.encode())
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def chunks_fingerprint(chunks: list[Chunk]) -> str:
    """SHA-256 over the chunks themselves (used when there is no folder to hash)."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(json.dumps(asdict(c), sort_keys=True).encode())
    return h.hexdigest()


def embedder_id(embedder) -> str:
    """Identifies the embedder, so switching (e.g. offline -> OpenAI) forces a rebuild."""
    return f"{type(embedder).__name__}:{getattr(embedder, 'model', '')}:{getattr(embedder, 'dim', '')}"


def _normalise(vectors: np.ndarray) -> np.ndarray:
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


class FaissVectorStore:
    """Chunks + their vectors in a FAISS inner-product index."""

    def __init__(self, index: faiss.Index, chunks: list[Chunk], fingerprint: str = ""):
        self.index = index
        self.chunks = chunks
        self.fingerprint = fingerprint

    @classmethod
    def build(cls, chunks: list[Chunk], embedder, fingerprint: str = "") -> "FaissVectorStore":
        vectors = _normalise(embedder.embed([c.heading + " " + c.text for c in chunks]))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, fingerprint)

    def search(self, query_vector: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (cosine scores, chunk ids), best first. k=None ranks every chunk."""
        k = self.index.ntotal if k is None else min(k, self.index.ntotal)
        q = _normalise(np.asarray(query_vector).reshape(1, -1))
        scores, ids = self.index.search(q, k)
        return scores[0], ids[0]

    # --- persistence ---------------------------------------------------------

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / INDEX_FILE))
        meta = {"fingerprint": self.fingerprint, "chunks": [asdict(c) for c in self.chunks]}
        (folder / META_FILE).write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "FaissVectorStore":
        folder = Path(folder)
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        index = faiss.read_index(str(folder / INDEX_FILE))
        return cls(index, [Chunk(**c) for c in meta["chunks"]], meta["fingerprint"])

    @classmethod
    def load_or_build(cls, chunks: list[Chunk], embedder, folder: str | Path, docs_fingerprint: str):
        """Load the saved index if it was built from the same docs with the same embedder;
        otherwise build a new one and save it. Returns (store, rebuilt: bool)."""
        fingerprint = f"{docs_fingerprint}|{embedder_id(embedder)}"
        folder = Path(folder)
        if (folder / INDEX_FILE).exists() and (folder / META_FILE).exists():
            try:
                store = cls.load(folder)
                if store.fingerprint == fingerprint:
                    return store, False
            except (OSError, ValueError, KeyError, RuntimeError):
                pass  # corrupt or old format: fall through and rebuild
        store = cls.build(chunks, embedder, fingerprint)
        store.save(folder)
        return store, True
