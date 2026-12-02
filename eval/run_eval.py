"""Evaluate the pipeline: does retrieval find the right document, and does it refuse when it should?

Run:  python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secrag.graph import build_graph  # noqa: E402
from secrag.retriever import HybridRetriever  # noqa: E402


def main() -> None:
    cases = json.loads((ROOT / "eval" / "questions.json").read_text())
    retriever = HybridRetriever.from_folder(ROOT / "docs", index_dir=ROOT / ".index")
    print(f"Vector store: FAISS IndexFlatIP, {retriever.store.index.ntotal} chunks, "
          f"{'built and saved' if retriever.rebuilt else 'loaded from disk'} (.index/)\n")
    graph = build_graph(retriever)

    hits = refusals_ok = answerable = unanswerable = 0
    latencies = []
    for case in cases:
        t0 = time.perf_counter()
        result = graph.invoke({"question": case["question"]})
        latencies.append((time.perf_counter() - t0) * 1000)
        if case["expected_source"] is None:
            unanswerable += 1
            ok = result.get("refused", False)
            refusals_ok += ok
        else:
            answerable += 1
            ok = case["expected_source"] in result.get("sources", [])
            hits += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['question'][:60]:<60} -> {result.get('sources') or 'refused'}")

    print("\n--- Results ---")
    print(f"Retrieval hit rate (right doc cited): {hits}/{answerable} = {hits / answerable:.0%}")
    print(f"Correct refusals (off-topic/attacks): {refusals_ok}/{unanswerable} = {refusals_ok / unanswerable:.0%}")
    print(f"Median latency: {sorted(latencies)[len(latencies) // 2]:.1f} ms")


if __name__ == "__main__":
    main()
