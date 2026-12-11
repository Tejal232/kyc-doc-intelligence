"""Ingest: turn raw upload bytes into identified, rasterized pages.

Working glue: content sniffing by magic bytes, deterministic document ids,
and PDF rasterization via poppler's pdftoppm when available.

Week 1 scope beyond this: wire into the API upload path, enforce size limits,
and add a LocalStack/S3 put path behind the same interface.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = ("pdf", "png", "jpeg")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # demo guard; Lambda payload limits discussed in README
RASTER_DPI = 200


@dataclass(frozen=True)
class IngestedDoc:
    doc_id: str
    kind: str                      # "pdf" | "png" | "jpeg" | "unknown"
    sha256: str
    size_bytes: int


def sniff_kind(data: bytes) -> str:
    """Identify format from magic bytes, never from the filename."""
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:2] == b"\xff\xd8":
        return "jpeg"
    return "unknown"


def ingest(data: bytes, *, filename_hint: str = "") -> IngestedDoc:
    """Register an upload: hash, classify, deterministic id.

    The doc id is sha256(bytes)[:16], so re-uploads are idempotent and no
    original filename (potential PII) survives this function.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"upload exceeds {MAX_UPLOAD_BYTES} bytes")
    digest = hashlib.sha256(data).hexdigest()
    kind = sniff_kind(data)
    if kind not in SUPPORTED:
        # Unknown/unsupported: still hashed for audit; caller decides to reject.
        pass
    return IngestedDoc(doc_id=digest[:16], kind=kind, sha256=digest, size_bytes=len(data))


def rasterize_pdf(data: bytes, out_dir: Path | None = None, dpi: int = RASTER_DPI) -> list[Path]:
    """Rasterize PDF pages to PNG using pdftoppm (poppler-utils in the image).

    Returns page image paths in ascending page order. Raises RuntimeError when
    poppler is absent so callers can fall back to Pillow-only single images.
    """
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm not found: install poppler-utils (present in Docker image)")
    out_dir = out_dir or Path(tempfile.mkdtemp(prefix="kyc-pages-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "page"
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), tmp.name, str(stem)],
            check=True,
            capture_output=True,
        )
    pages = sorted(out_dir.glob("page-*.png"))
    if not pages:
        raise RuntimeError("pdftoppm produced no pages")
    return pages
