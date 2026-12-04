"""Generate the scanned-style test documents in eval/ocr/ from existing advisory samples.

Run:  python eval/ocr/make_scans.py   (needs only Pillow; output is deterministic)

Each advisory is rendered as plain printed text on an A4 page at 150 dpi, then degraded to
imitate a real scan: a small rotation, Gaussian noise, blur, and for some files JPEG compression
or a low-resolution "phone photo". The degradation levels were fixed before any OCR was run.

Writes per document: the scan (.png/.jpg/.pdf), <name>.truth.txt (the exact printed text, the
reference for character accuracy) and <name>.expected.json (copied from eval/extraction/).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "eval" / "extraction"
OUT = ROOT / "eval" / "ocr"

# name, source sample, output format, rotation (deg), noise sigma, blur radius, scale, jpeg quality
SCANS = [
    ("scan01-reflected-xss", "01-reflected-xss.md", "png", 0.8, 8, 0.5, 1.0, None),
    ("scan02-sqli-login", "02-sqli-login.md", "jpg", -1.2, 12, 0.8, 1.0, 60),
    ("scan03-idor-invoices", "03-idor-invoices.md", "pdf", 0.5, 6, 0.4, 1.0, None),
    ("scan05-prompt-injection-phone", "05-prompt-injection-cvss.md", "png", 2.0, 20, 1.2, 0.5, None),
    ("scan07-csrf-settings", "07-csrf-settings.pdf", "pdf", -0.7, 10, 0.7, 1.0, None),
]

PAGE = (1240, 1754)  # A4 at 150 dpi
MARGIN, WIDTH_CHARS = 110, 80


def plain_lines(source: Path) -> list[str]:
    """The advisory as it would look printed: no markdown symbols."""
    if source.suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(p.extract_text() or "" for p in PdfReader(str(source)).pages)
    else:
        text = source.read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^#+\s*", "", line).replace("**", "").replace("`", "").strip()
        lines.append(line)
    return lines


def wrap(line: str, width: int) -> list[str]:
    words, out, cur = line.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + [cur] if cur else out or [""]


def render(lines: list[str]) -> tuple[Image.Image, list[str]]:
    img = Image.new("L", PAGE, 255)
    draw = ImageDraw.Draw(img)
    title_font, body_font = ImageFont.load_default(size=30), ImageFont.load_default(size=22)
    y, printed = MARGIN, []
    for i, line in enumerate(lines):
        font = title_font if i == 0 else body_font
        for part in wrap(line, 60 if i == 0 else WIDTH_CHARS) if line else [""]:
            draw.text((MARGIN, y), part, fill=0, font=font)
            y += 44 if i == 0 else 32
            if part:
                printed.append(part)
    return img, printed


def degrade(img: Image.Image, rotation: float, noise: float, blur: float, scale: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = img.rotate(rotation, resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img).astype(float) + rng.normal(0, noise, (img.height, img.width))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    return img


def main() -> None:
    random.seed(0)
    for n, (name, src, fmt, rot, noise, blur, scale, quality) in enumerate(SCANS):
        page, printed = render(plain_lines(SRC / src))
        scan = degrade(page, rot, noise, blur, scale, seed=n)
        path = OUT / f"{name}.{fmt}"
        if fmt == "jpg":
            scan.save(path, quality=quality)
        elif fmt == "pdf":
            scan.save(path, "PDF", resolution=150)  # image only: no text layer, like a real scan
        else:
            scan.save(path)
        (OUT / f"{name}.truth.txt").write_text("\n".join(printed) + "\n", encoding="utf-8")
        exp = json.loads((SRC / (Path(src).stem + ".expected.json")).read_text(encoding="utf-8"))
        exp = {"source": path.name, "clean_source": src, **{k: v for k, v in exp.items() if k != "source"}}
        (OUT / f"{name}.expected.json").write_text(json.dumps(exp, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
