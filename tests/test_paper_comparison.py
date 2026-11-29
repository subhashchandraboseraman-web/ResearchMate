"""Comprehensive tests for Stage 4 Multi-Paper Research Comparison & exports."""

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import extract_pages_with_pymupdf
from src.nlp.paper_comparator import (
    COMPARISON_DIMENSIONS,
    NOT_REPORTED_TEXT,
    compare_research_papers,
)
from src.reports.docx_report import build_comparison_docx_bytes
from src.reports.pdf_report import build_comparison_pdf_bytes


def _write_pdf(path: Path, page_texts) -> list:
    """Create a real multi-page PDF on disk and return extracted chunks."""
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for lines in page_texts:
        y = 740
        for line in lines:
            c.drawString(48, y, line)
            y -= 22
        c.showPage()
    c.save()
    path.write_bytes(buf.getvalue())
    pages = extract_pages_with_pymupdf(path)
    return chunk_extracted_pages(pages, chunk_size_words=240, overlap_words=30)


def _make_sample_paper(tmp_path: Path, filename: str, full: bool = True, topic: str = "edge") -> dict:
    """Generate distinct realistic paper payloads (either full 9-dimension or missing-section partial)."""
    pdf_path = tmp_path / filename
    if not full:
        chunks = _write_pdf(
            pdf_path,
            [
                [
                    "Lightweight Firmware Attestation for Legacy Microcontrollers",
                    "Abstract",
                    "This study proposes TinyAttest, a zero-trust firmware audit protocol for industrial endpoints.",
                    "1. Problem Statement",
                    "Legacy controllers struggle with unverified bootloads and eavesdropping vulnerabilities.",
                    "2. Research Objectives",
                    "Our primary research objective is to verify boot integrity inside 64 KB SRAM.",
                ],
                [
                    "3. Proposed Methodology",
                    "The proposed methodology hashes flash blocks using SHA-256 and AES session keys via MQTT.",
                    "4. Key Findings",
                    "Architectural review highlights deterministic verification overhead without cloud dependency.",
                ],
            ],
        )
    elif topic == "edge":
        chunks = _write_pdf(
            pdf_path,
            [
                [
                    "EdgeGuard: Predictive Maintenance and Intrusion Detection for IIoT",
                    "Abstract",
                    "This paper presents EdgeGuard, a federated CNN-LSTM architecture for smart grid IIoT monitoring.",
                    "1. Problem Statement",
                    "Cloud-only telemetry pipelines fail to meet millisecond anomaly detection latency deadlines.",
                    "2. Research Objectives",
                    "Our research objectives are to cut uplink bandwidth consumption and detect zero-day tampering.",
                ],
                [
                    "3. Proposed Methodology",
                    "EdgeGuard pairs quantized INT8 CNN-LSTM edge nodes with Isolation Forest and MQTT messaging.",
                    "4. Dataset Description",
                    "Evaluated using the CICIDS-2017 intrusion dataset and C-MAPSS turbofan run-to-failure logs.",
                ],
                [
                    "5. Experimental Results",
                    "EdgeGuard achieves 96.4% accuracy, 0.958 F1-score, and 72% lower uplink bandwidth usage.",
                    "6. Research Limitations",
                    "A key limitation is reliance on simulated testbed traces rather than multi-year live utility trials.",
                    "7. Conclusion",
                    "In conclusion, EdgeGuard strengthens real-time industrial reliability.",
                    "8. Future Research Directions",
                    "In future work, we plan to validate pilot sensors on substation transformers.",
                ],
            ],
        )
    elif topic == "bio":
        chunks = _write_pdf(
            pdf_path,
            [
                [
                    "MedSync: Encrypted Biomedical Signal Retrieval for Clinical Monitoring",
                    "Abstract",
                    "This study introduces MedSync, a transformer retrieval system for ECG arrhythmia triage.",
                    "1. Problem Statement",
                    "Manual ECG review bottlenecks delay early cardiac intervention in rural clinics.",
                    "2. Research Objectives",
                    "The objective is to improve multi-lead waveform classification precision under HIPAA constraints.",
                ],
                [
                    "3. Proposed Methodology",
                    "We train a BERT-based sequence encoder indexed in FAISS with RBAC access logging.",
                    "4. Dataset Description",
                    "Experiments utilize the MIT-BIH Arrhythmia corpus across 48 patient recordings.",
                ],
                [
                    "5. Experimental Results",
                    "MedSync reaches 93.8% F1-score and outperforms SVM baselines by 8.2 percentage points.",
                    "6. Research Limitations",
                    "Limited to single-hospital recordings with potential sensor-drift noise.",
                    "7. Future Research Directions",
                    "Future research will extend cross-hospital federated evaluation.",
                ],
            ],
        )
    else:
        chunks = _write_pdf(
            pdf_path,
            [
                [
                    f"Adaptive Analytics Study ({topic})",
                    "Abstract",
                    f"This study investigates {topic} optimization across distributed industrial sensor networks.",
                    "1. Problem Statement",
                    f"Conventional centralized architectures struggle with {topic} bottlenecks at scale.",
                    "2. Research Objectives",
                    f"Our research objective is to reduce {topic} latency using lightweight edge models.",
                ],
                [
                    "3. Proposed Methodology",
                    f"The proposed framework deploys Random Forest and LSTM estimators using LoRaWAN links for {topic}.",
                    "4. Dataset Description",
                    f"Benchmarked on the UNSW-NB15 dataset containing 120000 telemetry records for {topic}.",
                    "5. Experimental Results",
                    f"The proposed {topic} detector achieves 91.5% accuracy and reduces energy consumption by 44%.",
                    "6. Research Limitations",
                    f"A key limitation is missing cross-season drift validation for {topic}.",
                    "7. Future Research Directions",
                    f"In future work, we will test automated calibration in live {topic} deployments.",
                ],
            ],
        )

    return {
        "document": {
            "id": abs(hash(filename)) % 100000 + 1,
            "filename": filename,
            "page_count": max(c["page_number"] for c in chunks),
            "chunk_count": len(chunks),
        },
        "chunks": chunks,
        "cached_structured": None,
    }


def test_comparison_rejects_invalid_paper_counts(tmp_path: Path):
    """Ensure selecting fewer than 2 or more than 5 papers raises ValueError."""
    p1 = _make_sample_paper(tmp_path, "single_paper.pdf", full=True, topic="edge")
    with pytest.raises(ValueError, match="2 to 5"):
        compare_research_papers([p1])

    too_many = [_make_sample_paper(tmp_path, f"paper_{i}.pdf", topic=f"t{i}") for i in range(6)]
    with pytest.raises(ValueError, match="2 to 5"):
        compare_research_papers(too_many)


def test_two_paper_comparison_citations_and_missing_info_handling(tmp_path: Path):
    """Compare 2 papers (full vs partial), verify page citations against original PDFs and Not Reported markers."""
    p_full = _make_sample_paper(tmp_path, "edgeguard_full.pdf", full=True, topic="edge")
    p_partial = _make_sample_paper(tmp_path, "tinyattest_partial.pdf", full=False)

    res = compare_research_papers([p_full, p_partial])
    assert res["paper_count"] == 2
    assert res["dimensions"] == [d.title for d in COMPARISON_DIMENSIONS]
    assert len(res["comparison_matrix"]) == 9
    assert len(res["pairwise_similarity"]) == 2

    by_dim = {row["key"]: row for row in res["comparison_matrix"]}

    # Full paper has grounded dataset + experimental results + limitations + future work with valid pages
    full_ds = by_dim["datasets"]["cells"][0]
    assert full_ds["available"] is True
    assert 2 in full_ds["source_pages"]
    assert "edgeguard_full.pdf (Page 2)" in full_ds["citation"]

    full_res = by_dim["experimental_results"]["cells"][0]
    assert full_res["available"] is True
    assert 3 in full_res["source_pages"]
    assert any(m in full_res["summary"] for m in ("96.4", "0.958", "72%"))

    # Verify extracted source excerpts literally trace back to the original PDF pages
    orig_pages = {
        pg.page_number: pg.text.lower()
        for pg in extract_pages_with_pymupdf(tmp_path / "edgeguard_full.pdf")
    }
    for ev in full_ds["evidence"] + full_res["evidence"]:
        assert ev["text"][:35].lower() in orig_pages[ev["page_number"]]

    # Partial paper explicitly marks missing datasets/results/limitations/future work without fabrication
    for absent_key in ("datasets", "experimental_results", "limitations", "future_research_directions"):
        cell = by_dim[absent_key]["cells"][1]
        assert cell["available"] is False, f"{absent_key} must be unavailable on partial PDF"
        assert cell["summary"] == NOT_REPORTED_TEXT
        assert cell["citation"] == NOT_REPORTED_TEXT
        assert cell["source_pages"] == []

    # Gaps section highlights both explicit limitations and coverage asymmetry with citations
    gaps_text = " ".join(g["description"] + " " + g["citations"] for g in res["research_gaps"])
    assert "tinyattest_partial.pdf" in gaps_text
    assert "edgeguard_full.pdf" in gaps_text


def test_three_and_five_paper_comparison_and_pdf_docx_exports(tmp_path: Path):
    """Test 3-paper and 5-paper comparison matrices, Plotly similarity shapes, and PDF/DOCX exports."""
    papers_5 = [
        _make_sample_paper(tmp_path, "edgeguard.pdf", full=True, topic="edge"),
        _make_sample_paper(tmp_path, "medsync.pdf", full=True, topic="bio"),
        _make_sample_paper(tmp_path, "tinyattest.pdf", full=False),
        _make_sample_paper(tmp_path, "grid_telemetry.pdf", full=True, topic="smart-grid"),
        _make_sample_paper(tmp_path, "factory_vision.pdf", full=True, topic="manufacturing"),
    ]

    # 3-paper comparison
    res_3 = compare_research_papers(papers_5[:3])
    assert res_3["paper_count"] == 3
    assert len(res_3["comparison_matrix"]) == 9
    assert all(len(row["cells"]) == 3 for row in res_3["comparison_matrix"])
    assert len(res_3["pairwise_similarity"]) == 3

    # 5-paper comparison + PDF & DOCX reports
    res_5 = compare_research_papers(papers_5)
    assert res_5["paper_count"] == 5
    assert len(res_5["comparison_matrix"]) == 9
    assert all(len(row["cells"]) == 5 for row in res_5["comparison_matrix"])
    assert len(res_5["pairwise_similarity"]) == 5
    assert len(res_5["similarities"]) >= 1
    assert len(res_5["differences"]) >= 1
    assert len(res_5["research_gaps"]) >= 1

    pdf_bytes = build_comparison_pdf_bytes(res_5)
    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(BytesIO(pdf_bytes))
    pdf_txt = "\n".join(pg.extract_text() or "" for pg in reader.pages)
    assert "Multi-Paper Research Comparison Report" in pdf_txt
    assert "edgeguard.pdf" in pdf_txt
    assert NOT_REPORTED_TEXT in pdf_txt

    docx_bytes = build_comparison_docx_bytes(res_5)
    dx = DocxDocument(BytesIO(docx_bytes))
    dx_txt = "\n".join(p.text for p in dx.paragraphs)
    assert "ResearchMate Multi-Paper Research Comparison Report" in dx_txt
    assert len(dx.tables) == 2
    assert len(dx.tables[1].rows) == 10  # header + 9 dimensions
    assert len(dx.tables[1].columns) == 6  # Dimension + 5 papers


def test_comparison_history_persistence(tmp_path: Path):
    """Verify comparison results save, list, and delete cleanly in SQLite."""
    from src.database.db_manager import init_db
    from src.database.repositories import (
        delete_comparison_history_entry,
        list_comparison_history,
        save_comparison_history,
    )

    p1 = _make_sample_paper(tmp_path, "hist_p1.pdf", full=True, topic="edge")
    p2 = _make_sample_paper(tmp_path, "hist_p2.pdf", full=False)
    comp = compare_research_papers([p1, p2])

    db_file = tmp_path / "comp_history.db"
    init_db(db_file)
    cid = save_comparison_history(comp, db_path=db_file)

    rows = list_comparison_history(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["id"] == cid
    assert rows[0]["paper_count"] == 2
    assert rows[0]["filenames"] == ["hist_p1.pdf", "hist_p2.pdf"]
    assert rows[0]["result"]["grounded_cells"] == comp["grounded_cells"]

    delete_comparison_history_entry(cid, db_path=db_file)
    assert list_comparison_history(db_path=db_file) == []
