"""OCR for scanned documents: images (.png/.jpg) and PDF pages without a text layer.

Pipeline per page:

    image -> preprocess (grayscale, upscale if small, Otsu threshold) -> Tesseract -> text + confidence

* Tesseract does the recognition (through `pytesseract`). It is a separate program that has to
  be installed on the machine; if it is missing, `TesseractNotFoundError` explains how to install
  it instead of crashing with a stack trace.
* Scanned PDF pages are rendered to images with `pypdfium2` (pure pip install, no Poppler needed).
* The confidence is Tesseract's mean word confidence (0-100) for the page, so low-quality scans
  can be flagged for human review instead of being trusted silently.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MIN_WIDTH = 1600          # px; smaller scans are upscaled so letters are tall enough for Tesseract
RENDER_DPI = 300          # scanned PDF pages are rendered at this resolution
LOW_CONFIDENCE = 60.0     # pages below this mean confidence need human review

INSTALL_HELP = (
    "Tesseract OCR is not installed or not on PATH, so scanned documents can't be read.\n"
    "Install it, then restart:\n"
    "  Windows: winget install UB-Mannheim.TesseractOCR  (or the installer from "
    "https://github.com/UB-Mannheim/tesseract/wiki), then add C:\\Program Files\\Tesseract-OCR to PATH\n"
    "  macOS:   brew install tesseract\n"
    "  Linux:   sudo apt-get install -y tesseract-ocr\n"
    "Or set TESSERACT_CMD to the full path of tesseract(.exe)."
)


class TesseractNotFoundError(RuntimeError):
    """Raised with installation instructions when the Tesseract program is unavailable."""

    def __init__(self) -> None:
        super().__init__(INSTALL_HELP)


@dataclass
class PageText:
    page: int                       # 1-based page number
    text: str
    method: str                     # "text" (digital text layer) or "ocr"
    confidence: float | None = None  # mean Tesseract word confidence 0-100 (OCR pages only)
    seconds: float = 0.0            # time spent on OCR for this page


def _tesseract_cmd() -> str | None:
    import os

    return os.getenv("TESSERACT_CMD") or shutil.which("tesseract")


def tesseract_available() -> bool:
    return _tesseract_cmd() is not None


def _require_tesseract():
    cmd = _tesseract_cmd()
    if cmd is None:
        raise TesseractNotFoundError()
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's method: the grey level that best separates dark text from light paper."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    total, levels = gray.size, np.arange(256)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mean_all = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean_all * w0 / total - m0) ** 2 / (w0 * w1 / total)
    return int(np.nanargmax(between))


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale -> upscale small images -> black/white with an Otsu threshold.
    Deliberately simple: no deskewing or denoising (Tesseract copes with small rotations)."""
    gray = ImageOps.grayscale(ImageOps.exif_transpose(img))
    if gray.width < MIN_WIDTH:
        scale = MIN_WIDTH / gray.width
        gray = gray.resize((MIN_WIDTH, round(gray.height * scale)), Image.LANCZOS)
    arr = np.asarray(gray)
    return Image.fromarray(np.where(arr > otsu_threshold(arr), 255, 0).astype(np.uint8))


def ocr_image(img: Image.Image, page: int = 1) -> PageText:
    """Run Tesseract on one image. Text keeps Tesseract's line breaks; confidence is the mean
    over recognised words."""
    pytesseract = _require_tesseract()
    start = time.perf_counter()
    data = pytesseract.image_to_data(preprocess(img), output_type=pytesseract.Output.DICT, config="--psm 3")
    lines, confs, last = {}, [], None
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        if float(data["conf"][i]) >= 0:
            confs.append(float(data["conf"][i]))
    out = []
    for key in sorted(lines):
        if last is not None and key[:2] != last[:2]:
            out.append("")  # blank line between paragraphs/blocks
        out.append(" ".join(lines[key]))
        last = key
    return PageText(page, "\n".join(out), "ocr", round(float(np.mean(confs)), 1) if confs else 0.0,
                    time.perf_counter() - start)


def render_pdf_page(path: str | Path, index: int, dpi: int = RENDER_DPI) -> Image.Image:
    """Render one PDF page (0-based index) to a PIL image."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return pdf[index].render(scale=dpi / 72).to_pil()
    finally:
        pdf.close()


def ocr_image_file(path: str | Path) -> list[PageText]:
    """OCR an image file (all frames of a multi-page TIFF)."""
    pages = []
    with Image.open(path) as img:
        for n in range(getattr(img, "n_frames", 1)):
            img.seek(n)
            pages.append(ocr_image(img.copy(), page=n + 1))
    return pages
