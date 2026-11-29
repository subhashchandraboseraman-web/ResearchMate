"""PDF file validation, hashing, and disk persistence."""

import hashlib
import re
from pathlib import Path
from typing import Tuple

from config.settings import UPLOADS_DIR, ensure_directories


MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB upload safety cap


def sanitize_filename(filename: str) -> str:
    """Keep only safe filename characters while preserving the .pdf extension."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    if not cleaned:
        cleaned = "research_paper.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def compute_sha256(file_bytes: bytes) -> str:
    """Compute SHA-256 digest of uploaded PDF bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_pdf_bytes(file_bytes: bytes, max_size_bytes: int = MAX_PDF_SIZE_BYTES) -> Tuple[bool, str]:
    """Validate non-empty PDF bytes within size bounds and carrying a %PDF header."""
    if not file_bytes:
        return False, "Uploaded file is empty."
    if len(file_bytes) > max_size_bytes:
        return False, f"File exceeds the {max_size_bytes // (1024 * 1024)} MB safety limit."
    if not file_bytes.lstrip().startswith(b"%PDF"):
        return False, "File does not appear to have a valid PDF header (%PDF)."
    return True, ""


def save_uploaded_pdf(filename: str, file_bytes: bytes, file_hash: str) -> Path:
    """Save uploaded PDF bytes safely inside data/uploads using a collision-safe name."""
    ensure_directories()
    safe_name = sanitize_filename(filename)
    uploads_root = UPLOADS_DIR.resolve()
    target = (uploads_root / f"{file_hash[:10]}_{safe_name}").resolve()
    if not target.is_relative_to(uploads_root):
        raise ValueError("Unsafe upload path resolved outside uploads directory.")
    target.write_bytes(file_bytes)
    return target


def remove_uploaded_pdf_safe(file_path: str | None) -> None:
    """Delete a stored PDF only if it safely resolves inside data/uploads."""
    if not file_path:
        return
    try:
        uploads_root = UPLOADS_DIR.resolve()
        candidate = Path(file_path).resolve()
        if candidate.is_relative_to(uploads_root) and candidate.is_file():
            candidate.unlink()
    except OSError:
        pass


def format_file_size(size_bytes: int) -> str:
    """Convert byte count into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"
