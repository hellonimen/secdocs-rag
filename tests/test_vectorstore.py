import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from secrag.ingest import load_docs
from secrag.retriever import HashEmbedder, HybridRetriever
from secrag.vectorstore import FaissVectorStore, folder_fingerprint

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
QUESTIONS = [q["question"] for q in json.loads((ROOT / "eval" / "questions.json").read_text())]


@pytest.fixture(scope="module")
def chunks():
    return load_docs(DOCS)


def test_faiss_inner_product_equals_numpy_cosine(chunks):
    """IndexFlatIP on normalised vectors must give exactly the cosine scores and top hit
    of the previous in-memory NumPy implementation."""
    emb = HashEmbedder()
    store = FaissVectorStore.build(chunks, emb)
    vectors = emb.embed([c.heading + " " + c.text for c in chunks])
    for q in QUESTIONS:
        qv = emb.embed([q])[0]
        numpy_scores = vectors @ qv
        scores, ids = store.search(qv)
        assert ids[0] == int(np.argmax(numpy_scores))
        assert np.allclose(scores, numpy_scores[ids], atol=1e-5)


@pytest.mark.parametrize(
    "question,source",
    [
        ("How do I prevent SQL injection?", "sql-injection.md"),
        ("What does HSTS do?", "security-headers.md"),
        ("What is indirect prompt injection?", "prompt-injection.md"),
        ("Which header stops clickjacking?", "security-headers.md"),
    ],
)
def test_hybrid_top_result_unchanged_with_faiss(chunks, question, source):
    assert HybridRetriever(chunks, embedder=HashEmbedder()).search(question, k=1)[0][0].source == source


def test_save_then_load_gives_same_results(chunks, tmp_path):
    emb = HashEmbedder()
    built = HybridRetriever(chunks, embedder=emb, index_dir=tmp_path, docs_fingerprint="v1")
    assert built.rebuilt and (tmp_path / "faiss.index").exists()
    loaded = HybridRetriever(chunks, embedder=emb, index_dir=tmp_path, docs_fingerprint="v1")
    assert not loaded.rebuilt
    for q in QUESTIONS:
        a = [(c.id, round(s, 6)) for c, s in built.search(q, k=4)]
        b = [(c.id, round(s, 6)) for c, s in loaded.search(q, k=4)]
        assert a == b


def test_docs_change_triggers_rebuild(tmp_path):
    docs, index = tmp_path / "docs", tmp_path / ".index"
    shutil.copytree(DOCS, docs)
    first = HybridRetriever.from_folder(docs, embedder=HashEmbedder(), index_dir=index)
    again = HybridRetriever.from_folder(docs, embedder=HashEmbedder(), index_dir=index)
    assert first.rebuilt and not again.rebuilt

    (docs / "csrf.md").write_text("# CSRF\n## Prevention\nUse anti-CSRF tokens and SameSite cookies.\n")
    changed = HybridRetriever.from_folder(docs, embedder=HashEmbedder(), index_dir=index)
    assert changed.rebuilt
    assert changed.store.index.ntotal == first.store.index.ntotal + 1
    assert changed.search("How do I stop CSRF?", k=1)[0][0].source == "csrf.md"


def test_fingerprint_changes_with_content(tmp_path):
    (tmp_path / "a.md").write_text("# A\n## S\nOne.\n")
    before = folder_fingerprint(tmp_path)
    (tmp_path / "a.md").write_text("# A\n## S\nTwo.\n")
    assert folder_fingerprint(tmp_path) != before


def test_changing_embedder_triggers_rebuild(chunks, tmp_path):
    HybridRetriever(chunks, embedder=HashEmbedder(dim=4096), index_dir=tmp_path, docs_fingerprint="v1")
    other = HybridRetriever(chunks, embedder=HashEmbedder(dim=2048), index_dir=tmp_path, docs_fingerprint="v1")
    assert other.rebuilt and other.store.index.d == 2048
