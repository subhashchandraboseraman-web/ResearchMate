"""Unit tests for extraction quality warnings, noise cleanup, and summary deduplication."""

from io import BytesIO
from pathlib import Path

from reportlab.pdfgen import canvas

from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import (
    ExtractedPage,
    _remove_repeated_headers_footers,
    assess_extraction_quality,
    clean_extracted_text,
    extract_pages_with_pymupdf,
    is_ocr_available,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.qa_engine import _format_sources, _is_bibliography_chunk
from src.nlp.summarizer import (
    _clean_summary_text,
    _deduplicate_sentences,
    _extract_section_blocks,
)


def test_clean_extracted_text_normalizes_ligatures_and_boilerplate():
    raw = (
        "Provided proper attribution is provided, Google hereby grants permission\n"
        "reproduce the tables and figures in this paper solely\n"
        "Efﬁcient ﬂow of multi-\nhead attention.\n"
        "42\n"
    )
    cleaned = clean_extracted_text(raw)
    assert "Google hereby grants permission" not in cleaned
    assert "Efficient flow of multihead attention." in cleaned
    assert "\n42" not in cleaned


def test_remove_repeated_headers_footers_strips_running_lines():
    pages = [
        ExtractedPage(1, "IEEE Transactions Header\n\nBody paragraph one.", 6),
        ExtractedPage(2, "IEEE Transactions Header\n\nBody paragraph two.", 6),
        ExtractedPage(3, "IEEE Transactions Header\n\nBody paragraph three.", 6),
    ]
    cleaned = _remove_repeated_headers_footers(pages)
    assert all("IEEE Transactions Header" not in p.text for p in cleaned)
    assert "Body paragraph two." in cleaned[1].text


def test_assess_extraction_quality_warns_on_scanned_and_low_text_pdfs():
    scanned_like = [
        ExtractedPage(1, "", 0),
        ExtractedPage(2, "Scan", 1),
        ExtractedPage(3, "Only ten words appear on this entire figure page.", 9),
    ]
    warnings = assess_extraction_quality(scanned_like)
    assert any("scanned" in w.lower() for w in warnings)
    assert any("low extractable text" in w.lower() for w in warnings)


def test_section_extraction_skips_references_and_deduplicates_repetitions():
    chunks = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "Abstract\n\n"
                "We propose a neural retrieval model for scientific documents.\n\n"
                "References\n\n"
                "[1] A. Author. Prior paper. 2020.\n"
                "[2] B. Author. Another paper. 2021.\n\n"
                "Appendix A\n\n"
                "Input-Input Layer5 example text."
            ),
        }
    ]
    blocks = _extract_section_blocks(chunks)
    combined = " ".join(text for _, text in blocks)
    assert "neural retrieval model" in combined
    assert "Prior paper" not in combined
    assert "Input-Input" not in combined

    repetitive = [
        "Book your beach holiday package today with 50 percent discount.",
        "Book your beach holiday package today with 50 percent discount! Enjoy sunny resorts.",
    ]
    deduped = _deduplicate_sentences(repetitive)
    assert len(deduped) == 2
    assert deduped[1] == "Enjoy sunny resorts."
    assert _clean_summary_text("Results reached 28.4 BLEU [16.") == "Results reached 28.4 BLEU."


def test_qa_bibliography_filter_and_source_deduplication():
    bib = "[1] Smith et al. 2020. [2] Jones et al. 2021. [3] Lee et al. 2022."
    assert _is_bibliography_chunk(bib) is True
    assert _is_bibliography_chunk("The Transformer achieves 28.4 BLEU on WMT 2014.") is False

    sources = _format_sources(
        [
            {"filename": "paper.pdf", "page_number": 8, "score": 0.66, "content": "Chunk A"},
            {"filename": "paper.pdf", "page_number": 8, "score": 0.45, "content": "Chunk B"},
            {"filename": "paper.pdf", "page_number": 3, "score": 0.52, "content": "Chunk C"},
        ]
    )
    assert [(s["filename"], s["page_number"], s["score"]) for s in sources] == [
        ("paper.pdf", 8, 0.66),
        ("paper.pdf", 3, 0.52),
    ]


def test_scanned_page_detection_preserves_page_numbers_and_broken_word_cleanup(tmp_path: Path):
    # Soft-hyphen and intra-word hyphen spacing normalization
    cleaned = clean_extracted_text("micro\u00adprocessor fixed -interval LASA -IIoT")
    assert "microprocessor" in cleaned
    assert "fixed-interval" in cleaned
    assert "LASA-IIoT" in cleaned

    # Optional OCR availability check never fails even when binary/packages are absent
    assert isinstance(is_ocr_available(), bool)
    assert "ocr" in check_dependencies()

    # Build 3-page PDF where Page 2 has no text (simulates scanned image/figure page)
    pdf_path = tmp_path / "with_scanned_middle_page.pdf"
    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, "Page 1 Abstract: This study evaluates lightweight IoT encryption protocols on edge hardware.")
    c.showPage()
    # Page 2 deliberately blank / no selectable text
    c.showPage()
    c.drawString(72, 720, "Page 3 Results: Our detector achieves 97.2 percent accuracy with low energy overhead.")
    c.save()
    pdf_path.write_bytes(buf.getvalue())

    pages = extract_pages_with_pymupdf(pdf_path)
    assert len(pages) == 3
    assert pages[0].page_number == 1 and pages[0].is_scanned is False
    assert pages[1].page_number == 2 and pages[1].is_scanned is True
    assert pages[2].page_number == 3 and pages[2].is_scanned is False

    # Chunking must keep original PDF Page 3 intact (not renumbered to Page 2)
    chunks = chunk_extracted_pages(pages, chunk_size_words=50, overlap_words=10)
    assert [ch["page_number"] for ch in chunks] == [1, 3]


def test_repair_pdf_spacing_fixes_broken_words_and_preserves_valid_tokens():
    """Verify broken PDF words/hyphens repair cleanly without falsely joining legitimate prose words."""
    from src.ingestion.text_extractor import repair_pdf_spacing

    broken = (
        "Uplink bandwidth c onsumption and t he Secti on 8.2 authenti cation remain standalo ne "
        "with on- node and data -integrity filtering in a center across n nodes."
    )
    fixed = repair_pdf_spacing(broken)
    assert "consumption" in fixed
    assert "c onsumption" not in fixed
    assert "t he" not in fixed
    assert "the Section 8.2" in fixed
    assert "authentication" in fixed
    assert "standalone" in fixed
    assert "on-node" in fixed
    assert "data-integrity" in fixed
    # Legitimate spaces must remain separated
    assert "in a center" in fixed
    assert "across n nodes" in fixed
