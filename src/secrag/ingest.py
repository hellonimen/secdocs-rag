"""Load documents (Markdown, text, digital or scanned PDFs, images) and split them into chunks.

Scanned input is handled per page: a PDF page whose text layer has fewer than
MIN_TEXT_CHARS characters is treated as a scan and sent to OCR (see ocr.py). Every page
records which method produced its text ("text" or "ocr").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from secrag.ocr import IMAGE_SUFFIXES, PageText, ocr_image, ocr_image_file, render_pdf_page

SUPPORTED_SUFFIXES = {".md", ".pdf"} | IMAGE_SUFFIXES
MIN_TEXT_CHARS = 20  # a PDF page with less extractable text than this is treated as scanned


@dataclass
class Chunk:
    id: str        # e.g. "xss.md#2"
    source: str    # file name, used for citations
    heading: str   # section heading the chunk came from
    text: str
    method: str = "text"  # "text" or "ocr": how the text was obtained


def chunk_markdown(source: str, text: str, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    """Split by '##' sections first (keeps related sentences together), then by size.

    Long sections are cut into windows of max_chars with `overlap` characters repeated,
    so a sentence that falls on a boundary is still found whole in one chunk.
    """
    title, sections, heading, buf = "", [], "", []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if buf:
                sections.append((heading, " ".join(buf)))
            heading, buf = line[3:].strip(), []
        elif line.strip():
            buf.append(line.strip())
    if buf:
        sections.append((heading, " ".join(buf)))

    chunks: list[Chunk] = []
    for heading, body in sections:
        full_heading = f"{title} - {heading}" if heading else title
        start = 0
        while start < len(body):
            piece = body[start : start + max_chars]
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, full_heading, piece))
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap
    return chunks


def split_sized(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
    """Cut text into windows of max_chars, repeating `overlap` characters between windows."""
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start : start + max_chars])
        if start + max_chars >= len(text):
            break
        start += max_chars - overlap
    return pieces


def _pdf_text_layer(path: str | Path) -> list[str]:
    from pypdf import PdfReader

    pages = []
    for page in PdfReader(str(path)).pages:
        lines = [" ".join(line.split()) for line in (page.extract_text() or "").splitlines()]
        pages.append("\n".join(line for line in lines if line))
    return pages


def read_pages(path: str | Path) -> list[PageText]:
    """Text of every page, with the method used. Digital PDF pages use their text layer;
    PDF pages with (almost) no text and image files go through OCR."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return ocr_image_file(path)
    if suffix == ".pdf":
        pages = []
        for i, text in enumerate(_pdf_text_layer(path)):
            if len(text.strip()) >= MIN_TEXT_CHARS:
                pages.append(PageText(i + 1, text, "text"))
            else:
                pages.append(ocr_image(render_pdf_page(path, i), page=i + 1))
        return pages
    return [PageText(1, path.read_text(encoding="utf-8"), "text")]


def read_pdf_pages(path: str | Path) -> list[str]:
    """Text of each PDF page (text layer, or OCR for scanned pages)."""
    return [p.text for p in read_pages(path)]


def read_text(path: str | Path) -> str:
    """Whole document as plain text, pages joined by newlines."""
    return "\n".join(p.text for p in read_pages(path))


def chunk_pages(path: str | Path, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    """PDFs and images: one heading per page ("file - page N"), then the same size/overlap
    split as markdown. Each chunk keeps the page's method ("text" or "ocr")."""
    path = Path(path)
    chunks: list[Chunk] = []
    for page in read_pages(path):
        for piece in split_sized(" ".join(page.text.split()), max_chars, overlap):
            chunks.append(Chunk(f"{path.name}#{len(chunks)}", path.name, f"{path.stem} - page {page.page}",
                                piece, page.method))
    return chunks


chunk_pdf = chunk_pages  # backwards-compatible name


def load_docs(folder: str | Path) -> list[Chunk]:
    """Read every supported file in a folder (.md, .pdf, images) and return all chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".md":
            chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
        elif suffix == ".pdf" or suffix in IMAGE_SUFFIXES:
            chunks.extend(chunk_pages(path))
    return chunks
