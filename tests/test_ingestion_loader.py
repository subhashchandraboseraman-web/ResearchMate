"""Unit tests for PDF validation, filename sanitization, and size formatting."""

from src.ingestion.pdf_loader import (
    compute_sha256,
    format_file_size,
    sanitize_filename,
    validate_pdf_bytes,
)


def test_validate_pdf_bytes():
    ok, msg = validate_pdf_bytes(b"")
    assert not ok
    assert "empty" in msg.lower()

    ok, msg = validate_pdf_bytes(b"not a pdf")
    assert not ok
    assert "header" in msg.lower()

    ok, msg = validate_pdf_bytes(b"%PDF-1.7\n...")
    assert ok
    assert msg == ""


def test_sanitize_filename():
    assert sanitize_filename("../../My Paper (v1).pdf") == "My_Paper_v1_.pdf"
    assert sanitize_filename("notes") == "notes.pdf"


def test_format_file_size_and_hash():
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(3 * 1024 * 1024) == "3.00 MB"
    assert len(compute_sha256(b"%PDF-1.4")) == 64


def test_pdf_size_limit_and_safe_path_cleanup(tmp_path):
    from config.settings import UPLOADS_DIR
    from src.ingestion.pdf_loader import remove_uploaded_pdf_safe, save_uploaded_pdf

    ok, msg = validate_pdf_bytes(b"%PDF-1.7 test", max_size_bytes=5)
    assert not ok
    assert "safety limit" in msg.lower()

    # Path outside data/uploads must NEVER be deleted by remove_uploaded_pdf_safe
    outside = tmp_path / "keep_me.pdf"
    outside.write_bytes(b"%PDF-1.4 keep")
    remove_uploaded_pdf_safe(str(outside))
    assert outside.exists()

    # File stored inside data/uploads deletes cleanly
    saved = save_uploaded_pdf("safe_cleanup_test.pdf", b"%PDF-1.4 temp", "deadbeef123456")
    assert saved.parent.resolve() == UPLOADS_DIR.resolve()
    assert saved.exists()
    remove_uploaded_pdf_safe(str(saved))
    assert not saved.exists()
