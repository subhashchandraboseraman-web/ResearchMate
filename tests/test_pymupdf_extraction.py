"""Integration test verifying PyMuPDF extraction on a generated multi-page PDF."""

from io import BytesIO
from pathlib import Path

from reportlab.pdfgen import canvas

from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import extract_pages_with_pymupdf, inspect_pdf_page_count


def test_pymupdf_extracts_multipage_pdf_and_preserves_pages(tmp_path: Path):
    pdf_path = tmp_path / "sample_research.pdf"
    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, "Page one discusses neural retrieval systems and transformers.")
    c.showPage()
    c.drawString(72, 720, "Page two evaluates precision, recall, and latency metrics.")
    c.save()

    pdf_bytes = buf.getvalue()
    pdf_path.write_bytes(pdf_bytes)

    assert inspect_pdf_page_count(pdf_bytes) == 2

    pages = extract_pages_with_pymupdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "neural retrieval" in pages[0].text
    assert pages[1].page_number == 2
    assert "precision" in pages[1].text

    chunks = chunk_extracted_pages(pages, chunk_size_words=50, overlap_words=10)
    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2
