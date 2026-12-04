import io
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter

from secrag import ocr
from secrag.extract import extract_file
from secrag.ingest import load_docs, read_pages
from secrag.ocr import TesseractNotFoundError, otsu_threshold, preprocess, tesseract_available

ROOT = Path(__file__).resolve().parents[1]
DIGITAL_PDF = ROOT / "eval" / "extraction" / "07-csrf-settings.pdf"
SCAN_PNG = ROOT / "eval" / "ocr" / "scan01-reflected-xss.png"

# Skipped on a laptop without Tesseract; on CI (where GitHub sets CI=true) they must run, so a
# missing Tesseract there fails the build instead of silently skipping the OCR tests.
needs_tesseract = pytest.mark.skipif(not tesseract_available() and not os.getenv("CI"),
                                     reason="Tesseract is not installed")

LINES = ["Advisory: Reflected XSS in search", "Severity: High", "CWE: CWE-79",
         "Affected component: Customer portal search page",
         "Summary", "The search page echoes the query parameter without escaping it.",
         "Remediation", "Escape the value for the HTML context before rendering it."]


def make_page(lines=LINES, size=(1240, 900), font_size=26) -> Image.Image:
    img = Image.new("L", size, 255)
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=font_size)
    for i, line in enumerate(lines):
        draw.text((80, 80 + i * 42), line, fill=0, font=font)
    return img


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


# --- preprocessing (no Tesseract needed) -------------------------------------------------

def test_otsu_threshold_separates_dark_and_light():
    arr = np.array([[20] * 50 + [230] * 50], dtype=np.uint8)
    assert 20 <= otsu_threshold(arr) < 230


def test_preprocess_gives_upscaled_black_and_white():
    small = make_page(size=(600, 400), font_size=14).convert("RGB")
    out = preprocess(small)
    assert out.mode == "L" and out.width == ocr.MIN_WIDTH
    assert set(np.unique(np.asarray(out))) <= {0, 255}


# --- missing Tesseract: clear error, not a crash -----------------------------------------

def test_missing_tesseract_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    path = tmp_path / "scan.png"
    make_page().save(path)
    with pytest.raises(TesseractNotFoundError) as e:
        read_pages(path)
    assert "Install it" in str(e.value) and "Windows" in str(e.value)


def test_missing_tesseract_api_returns_503(monkeypatch):
    from secrag.api import app

    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    buf = io.BytesIO()
    make_page().save(buf, "PNG")
    r = TestClient(app).post("/extract", files={"file": ("scan.png", buf.getvalue(), "image/png")})
    assert r.status_code == 503 and "Tesseract" in r.json()["detail"]


def test_digital_pdf_does_not_need_tesseract(monkeypatch):
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    pages = read_pages(DIGITAL_PDF)
    assert [p.method for p in pages] == ["text"] and "CWE-352" in pages[0].text


# --- OCR on a generated image with known text --------------------------------------------

@needs_tesseract
def test_ocr_reads_known_text_with_high_confidence():
    page = ocr.ocr_image(make_page())
    words = page.text.split()
    for expected in ["Severity:", "High", "CWE-79", "Remediation", "escaping"]:
        assert expected in words or expected in page.text
    assert page.method == "ocr" and page.confidence > 80


@needs_tesseract
def test_noisier_image_gets_lower_confidence():
    clean = make_page()
    rng = np.random.default_rng(0)
    small = clean.resize((clean.width // 3, clean.height // 3))
    noisy = Image.fromarray(np.clip(np.asarray(small, float) + rng.normal(0, 60, (small.height, small.width)),
                                    0, 255).astype(np.uint8))
    assert ocr.ocr_image(noisy).confidence < ocr.ocr_image(clean).confidence


# --- scanned-PDF auto-detection ----------------------------------------------------------

def _scanned_pdf(path: Path) -> Path:
    make_page().convert("RGB").save(path, "PDF", resolution=150)  # image only, no text layer
    return path


@needs_tesseract
def test_scanned_pdf_page_is_ocred(tmp_path):
    pages = read_pages(_scanned_pdf(tmp_path / "scan.pdf"))
    assert [p.method for p in pages] == ["ocr"] and "CWE-79" in pages[0].text
    assert pages[0].confidence is not None


@needs_tesseract
def test_mixed_pdf_records_method_per_page(tmp_path):
    writer = PdfWriter()
    for src in (DIGITAL_PDF, _scanned_pdf(tmp_path / "scan.pdf")):
        for page in PdfReader(str(src)).pages:
            writer.add_page(page)
    mixed = tmp_path / "mixed.pdf"
    with open(mixed, "wb") as f:
        writer.write(f)
    assert [p.method for p in read_pages(mixed)] == ["text", "ocr"]
    result = extract_file(mixed, structured_llm=None)
    assert result.method == "mixed" and [p["method"] for p in result.pages] == ["text", "ocr"]


@needs_tesseract
def test_scanned_pdf_chunks_are_marked_ocr(tmp_path):
    _scanned_pdf(tmp_path / "scan.pdf")
    chunks = load_docs(tmp_path)
    assert chunks and all(c.method == "ocr" for c in chunks)


# --- extraction with OCR, and the low-confidence warning --------------------------------

@needs_tesseract
def test_extract_from_image_reports_method_and_confidence(tmp_path):
    path = tmp_path / "scan.png"
    make_page().save(path)
    result = extract_file(path, structured_llm=None)
    assert result.method == "ocr" and result.ocr_confidence > 60
    assert result.fields["severity"] == "high" and result.fields["cwe_id"] == "CWE-79"
    assert result.warnings == [] and not result.needs_review


@needs_tesseract
def test_low_confidence_adds_review_warning(tmp_path):
    path = tmp_path / "scan.png"
    make_page().save(path)
    result = extract_file(path, structured_llm=None, low_confidence=101)  # force "too low"
    assert result.valid  # the schema is satisfied...
    assert result.needs_review and "needs human review" in result.warnings[0]  # ...but it's flagged


def test_digital_documents_have_no_ocr_fields():
    result = extract_file(DIGITAL_PDF, structured_llm=None)
    assert result.method == "text" and result.ocr_confidence is None and result.warnings == []


@needs_tesseract
def test_extract_endpoint_with_image_upload():
    from secrag.api import app

    with open(SCAN_PNG, "rb") as f:
        r = TestClient(app).post("/extract", files={"file": ("scan01.png", f, "image/png")})
    body = r.json()
    assert r.status_code == 200 and body["method"] == "ocr"
    assert body["ocr_confidence"] > 60 and body["fields"]["cwe_id"] == "CWE-79"
    assert body["pages"][0]["method"] == "ocr"
