"""Load markdown documents and split them into chunks for retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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


def load_docs(folder: str | Path) -> list[Chunk]:
    """Read every .md file in a folder and return all chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    return chunks
