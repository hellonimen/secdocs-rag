"""Evaluate structured extraction against hand-written expected JSON.

Run:  python eval/run_extraction_eval.py

Scoring rules (per field, per document):
* severity, cwe_id: exact match after post-processing (null must match null).
* title, affected_component: case-insensitive match after collapsing whitespace.
* summary, remediation: token F1 >= 0.8 against the expected text.
Reports field-level accuracy, the schema-valid rate, whether validity matched the expected
outcome (two samples are meant to fail validation), and median latency.

Two sets are scored separately:
* eval/extraction/          8 samples the offline rules were developed against (optimistic)
* eval/extraction/holdout/  3 samples written after the rules were frozen (closer to unseen data)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secrag.extract import FIELDS, default_structured_llm, extract_file  # noqa: E402

SAMPLES = ROOT / "eval" / "extraction"
EXACT = {"severity", "cwe_id"}
NORMALISED = {"title", "affected_component"}
F1_THRESHOLD = 0.8


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return 0.0
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def field_correct(field: str, pred, gold) -> bool:
    if gold is None or pred is None:
        return pred is None and gold is None
    if field in EXACT:
        return pred == gold
    if field in NORMALISED:
        return " ".join(pred.lower().split()) == " ".join(gold.lower().split())
    return token_f1(pred, gold) >= F1_THRESHOLD


def evaluate(folder: Path, label: str, llm) -> None:
    mode = "llm" if llm is not None else "offline"
    print(f"=== {label} ===")
    expected_files = sorted(folder.glob("*.expected.json"))
    per_field = {f: 0 for f in FIELDS}
    valid_count = validity_matches = 0
    latencies = []

    for exp_path in expected_files:
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        result = extract_file(folder / exp["source"], structured_llm=llm)
        latencies.append((time.perf_counter() - t0) * 1000)

        misses = [f for f in FIELDS if not field_correct(f, result.fields.get(f), exp["fields"][f])]
        for f in FIELDS:
            per_field[f] += f not in misses
        valid_count += result.valid
        validity_matches += result.valid == exp["expected_valid"]
        status = "valid  " if result.valid else "INVALID"
        print(f"{exp['source']:<32} {status} {len(FIELDS) - len(misses)}/{len(FIELDS)} fields"
              + (f"  missed: {', '.join(misses)}" if misses else ""))
        for e in result.errors:
            print(f"{'':<34}- {e}")

    n = len(expected_files)
    total = sum(per_field.values())
    print(f"\n--- {label}: extraction results ({mode} mode, {n} documents) ---")
    for f in FIELDS:
        print(f"  {f:<20} {per_field[f]}/{n} = {per_field[f] / n:.0%}")
    print(f"Field-level accuracy (all fields): {total}/{n * len(FIELDS)} = {total / (n * len(FIELDS)):.1%}")
    print(f"Schema-valid rate: {valid_count}/{n} = {valid_count / n:.0%}")
    print(f"Validity matched expected (bad inputs flagged, good inputs passed): {validity_matches}/{n}")
    print(f"Median latency: {sorted(latencies)[len(latencies) // 2]:.1f} ms\n")


def main() -> None:
    llm = default_structured_llm()
    evaluate(SAMPLES, "Development set", llm)
    evaluate(SAMPLES / "holdout", "Held-out set", llm)


if __name__ == "__main__":
    main()
