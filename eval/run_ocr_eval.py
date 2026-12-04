"""Evaluate OCR on the scanned-style documents in eval/ocr/ (made by eval/ocr/make_scans.py).

Run:  python eval/run_ocr_eval.py        (needs Tesseract installed)

Per document it reports:
* character accuracy = 1 - (character edit distance / reference length), on whitespace-normalised
  text, against <name>.truth.txt (the exact printed text); word accuracy the same on words;
* extraction field accuracy on the OCR'd document vs. the expected JSON, next to the field
  accuracy of the same document read from its clean digital source (same extractor, same
  scoring rules as eval/run_extraction_eval.py);
* whether the document was flagged for low OCR confidence, and OCR seconds per page.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from run_extraction_eval import field_correct  # noqa: E402

from secrag.extract import FIELDS, default_structured_llm, extract_file  # noqa: E402
from secrag.ingest import read_pages  # noqa: E402
from secrag.ocr import LOW_CONFIDENCE, TesseractNotFoundError, tesseract_available  # noqa: E402

OCR_DIR = ROOT / "eval" / "ocr"
CLEAN_DIR = ROOT / "eval" / "extraction"


def edit_distance(a: list | str, b: list | str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def accuracy(pred, ref) -> float:
    return max(0.0, 1 - edit_distance(pred, ref) / max(1, len(ref)))


def norm(text: str) -> str:
    return " ".join(text.split())


def score(fields: dict, expected: dict) -> int:
    return sum(field_correct(f, fields.get(f), expected[f]) for f in FIELDS)


def main() -> None:
    if not tesseract_available():
        raise SystemExit(str(TesseractNotFoundError()))
    llm = default_structured_llm()
    mode = "llm" if llm is not None else "offline"
    rows, page_seconds = [], []
    for exp_path in sorted(OCR_DIR.glob("*.expected.json")):
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        scan = OCR_DIR / exp["source"]
        truth = (OCR_DIR / exp_path.name.replace(".expected.json", ".truth.txt")).read_text(encoding="utf-8")

        t0 = time.perf_counter()
        pages = read_pages(scan)
        elapsed = time.perf_counter() - t0
        page_seconds += [elapsed / len(pages)] * len(pages)
        text = "\n".join(p.text for p in pages)

        char_acc = accuracy(norm(text), norm(truth))
        word_acc = accuracy(norm(text).split(), norm(truth).split())
        ocr_result = extract_file(scan, structured_llm=llm)
        clean_result = extract_file(CLEAN_DIR / exp["clean_source"], structured_llm=llm)
        ocr_fields, clean_fields = score(ocr_result.fields, exp["fields"]), score(clean_result.fields, exp["fields"])
        misses = [f for f in FIELDS if not field_correct(f, ocr_result.fields.get(f), exp["fields"][f])]
        flagged = bool(ocr_result.warnings)
        rows.append((char_acc, word_acc, ocr_fields, clean_fields, flagged, ocr_result.valid))
        print(f"{exp['source']:<38} conf {ocr_result.ocr_confidence:>5.1f}  chars {char_acc:6.1%}  words {word_acc:6.1%}"
              f"  fields OCR {ocr_fields}/6 vs clean {clean_fields}/6"
              f"  {'FLAGGED' if flagged else 'ok     '}  {'valid' if ocr_result.valid else 'INVALID'}"
              + (f"  missed: {', '.join(misses)}" if misses else ""))
        for e in ocr_result.errors + ocr_result.warnings:
            print(f"{'':<40}- {e}")

    n = len(rows)
    ocr_total, clean_total = sum(r[2] for r in rows), sum(r[3] for r in rows)
    print(f"\n--- OCR results ({n} scanned documents, extraction in {mode} mode) ---")
    print(f"Character accuracy (mean): {statistics.mean(r[0] for r in rows):.1%}")
    print(f"Word accuracy (mean):      {statistics.mean(r[1] for r in rows):.1%}")
    print(f"Field accuracy on OCR'd documents: {ocr_total}/{n * 6} = {ocr_total / (n * 6):.1%}")
    print(f"Field accuracy on the same documents from clean text: {clean_total}/{n * 6} = {clean_total / (n * 6):.1%}")
    print(f"Schema-valid after OCR: {sum(r[5] for r in rows)}/{n}")
    print(f"Flagged for low OCR confidence (< {LOW_CONFIDENCE:.0f}): {sum(r[4] for r in rows)}/{n}")
    print(f"Median OCR latency per page: {statistics.median(page_seconds):.2f} s")


if __name__ == "__main__":
    main()
