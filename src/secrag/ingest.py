"""Load markdown and PDF documents and split them into chunks for retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".pdf"}


@dataclass
class Chunk:
    id: str        # e.g. "xss.md#2"
    source: str    # file name, used for citations
    heading: str   # section heading the chunk came from
    text: str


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


def read_pdf_pages(path: str | Path) -> list[str]:
    """Extract the text of each page of a PDF with pypdf (text-based PDFs; no OCR)."""
    from pypdf import PdfReader

    pages = []
    for page in PdfReader(str(path)).pages:
        lines = [" ".join(line.split()) for line in (page.extract_text() or "").splitlines()]
        pages.append("\n".join(line for line in lines if line))
    return pages


def read_text(path: str | Path) -> str:
    """Whole document as plain text (.md as-is, .pdf pages joined by newlines)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return "\n".join(read_pdf_pages(path))
    return path.read_text(encoding="utf-8")


def chunk_pdf(path: str | Path, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    """One heading per page ("file - page N"), then the same size/overlap split as markdown."""
    path = Path(path)
    chunks: list[Chunk] = []
    for n, page_text in enumerate(read_pdf_pages(path), start=1):
        for piece in split_sized(" ".join(page_text.split()), max_chars, overlap):
            chunks.append(Chunk(f"{path.name}#{len(chunks)}", path.name, f"{path.stem} - page {n}", piece))
    return chunks


def load_docs(folder: str | Path) -> list[Chunk]:
    """Read every .md and .pdf file in a folder and return all chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".md":
            chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
        elif path.suffix.lower() == ".pdf":
            chunks.extend(chunk_pdf(path))
    return chunks
