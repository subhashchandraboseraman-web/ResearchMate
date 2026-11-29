"""Unit tests for PDF academic report generation."""

from src.reports.pdf_report import build_research_pdf_bytes


def test_build_research_pdf_bytes_produces_valid_pdf():
    doc = {
        "filename": "sample_paper.pdf",
        "status": "Processed",
        "page_count": 4,
        "word_count": 1500,
        "chunk_count": 5,
        "uploaded_at": "2026-11-27 18:00:00",
        "processed_at": "2026-11-27 18:00:05",
    }
    summary = {
        "short_summary": "A concise summary of the paper.",
        "detailed_summary": "Paragraph one.\n\nParagraph two.",
        "keywords": [{"keyword": "deep learning", "score": 0.91}],
    }
    qas = [
        {
            "question": "What method is proposed?",
            "answer": "A neural retrieval pipeline.",
            "sources": [{"filename": "sample_paper.pdf", "page_number": 2}],
        }
    ]
    pdf_bytes = build_research_pdf_bytes(doc, summary, qas)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500
