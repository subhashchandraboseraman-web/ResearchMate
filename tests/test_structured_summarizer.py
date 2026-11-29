"""Automated tests for Stage 3 structured 11-section summarization, exports, and history."""

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.database.db_manager import init_db
from src.database.repositories import (
    create_document,
    delete_summary_history_entry,
    get_latest_structured_summary,
    list_summary_history,
    mark_document_processed,
    save_summary_history,
)
from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.text_extractor import extract_pages_with_pymupdf
from src.nlp.structured_summarizer import (
    STRUCTURED_SECTION_SPECS,
    generate_structured_paper_summary,
)
from src.reports.docx_report import build_research_docx_bytes
from src.reports.pdf_report import build_research_pdf_bytes


def _build_10page_technical_pdf(target_path: Path) -> None:
    """Create a realistic 10-page research paper PDF covering all 11 canonical sections."""
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    pages = [
        [
            "Adaptive Edge Intrusion Detection for Cyber-Physical Grids",
            "Abstract",
            "This study presents ShieldEdge, an adaptive edge-cloud security framework for real-time telemetry.",
            "Existing perimeter firewalls fail to detect zero-day payload tampering in sub-station sensors.",
        ],
        [
            "1. Introduction and Problem Statement",
            "Industrial grid operators struggle with high false-alarm bottlenecks and unencrypted legacy links.",
            "Centralized cloud inspection introduces unacceptable latency delays for protective relay actuation.",
            "Our research objective is to minimize detection latency while preserving privacy on constrained nodes.",
        ],
        [
            "2. Research Objectives and Contributions",
            "We aim to design a two-tier anomaly detector capable of operating inside 256 KB RAM.",
            "A secondary objective is to validate throughput scalability across 500 concurrent substation nodes.",
        ],
        [
            "3. Proposed Methodology",
            "The proposed architecture pairs a lightweight feature extractor at the fog layer with federated cloud updates.",
            "Packet flow windows are normalized every 10 seconds before scoring via an online ensemble workflow.",
        ],
        [
            "4. Technologies and Algorithms Used",
            "ShieldEdge uses a quantized INT8 MobileNetV3 autoencoder, Isolation Forest, Mahalanobis distance, MQTT, and RBAC.",
            "Inference pipelines are compiled in PyTorch and indexed in FAISS for fast historical signature lookup.",
        ],
        [
            "5. Dataset Description",
            "We evaluated the benchmark using the CICIDS-2017 intrusion dataset combined with UNSW-NB15 network traces.",
            "The dataset contains 185000 labeled packet windows split 70 percent for training and 30 percent held-out testing.",
        ],
        [
            "6. Experimental Results",
            "ShieldEdge achieved 96.4% accuracy, 0.958 F1-score, and 11.2 ms detection latency on edge hardware.",
            "Compared against a cloud-only LSTM baseline, uplink bandwidth usage dropped by 78% at scale.",
        ],
        [
            "7. Key Findings",
            "Experiments demonstrate that combining Mahalanobis fast-path filtering with Isolation Forest cuts false alarms.",
            "Localized edge scoring reveals compounding benefits in both latency determinism and battery longevity.",
        ],
        [
            "8. Research Limitations",
            "A key limitation is that evaluation relied on a simulated testbed rather than a multi-year live utility rollout.",
            "Furthermore, zero-day scoring requires periodic human operator feedback because labeled zero-day samples are scarce.",
        ],
        [
            "9. Conclusion",
            "In conclusion, this paper demonstrated a lightweight, accurate intrusion pipeline for industrial grid telemetry.",
            "10. Future Research Directions",
            "In future work, we plan to deploy pilot sensors on live substations and study unsupervised drift adaptation.",
        ],
    ]
    for lines in pages:
        y = 740
        for line in lines:
            c.drawString(48, y, line)
            y -= 22
        c.showPage()
    c.save()
    target_path.write_bytes(buf.getvalue())


def test_short_paper_with_missing_sections_avoids_hallucination():
    """Verify missing sections (Dataset, Experimental Results, Limitations, Future Work) are flagged honestly."""
    short_chunks = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "Abstract\n"
                "This paper introduces TinyAudit, a conceptual framework for auditing firmware integrity.\n"
                "Problem Statement\n"
                "Legacy embedded devices struggle with unverified firmware updates and tampering bottlenecks."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 2,
            "content": (
                "Proposed Methodology\n"
                "Our proposed framework hashes boot images at startup using a layered verification workflow.\n"
                "Conclusion\n"
                "In conclusion, deterministic boot checks simplify static firmware auditing."
            ),
        },
    ]

    res = generate_structured_paper_summary(short_chunks, summary_length="Short")
    assert res["summary_length"] == "Short"
    sections = res["sections"]
    assert len(sections) == 11
    assert [s["title"] for s in sections] == [spec.title for spec in STRUCTURED_SECTION_SPECS]

    by_key = {s["key"]: s for s in sections}
    assert by_key["abstract_summary"]["available"] is True
    assert 1 in by_key["abstract_summary"]["source_pages"]
    assert by_key["proposed_methodology"]["available"] is True
    assert by_key["conclusion"]["available"] is True
    assert 2 in by_key["conclusion"]["source_pages"]

    # Absent factual sections must explicitly indicate unavailability and cite zero pages
    for missing_key in (
        "dataset_description",
        "experimental_results",
        "research_limitations",
        "future_research_directions",
    ):
        assert by_key[missing_key]["available"] is False, f"{missing_key} should be marked unavailable"
        assert by_key[missing_key]["source_pages"] == []
        assert "not available" in by_key[missing_key]["summary"].lower()


def test_long_multipage_pdf_extraction_length_modes_citations_and_exports(tmp_path: Path):
    """Verify full 10-page PDF extraction, all 11 sections, length modes, PDF/DOCX exports, and SQLite history."""
    pdf_path = tmp_path / "shieldedge_long_paper.pdf"
    _build_10page_technical_pdf(pdf_path)

    pages = extract_pages_with_pymupdf(pdf_path)
    assert len(pages) == 10
    chunks = chunk_extracted_pages(pages, chunk_size_words=250, overlap_words=40)
    assert len(chunks) >= 10

    short_res = generate_structured_paper_summary(chunks, summary_length="Short")
    detailed_res = generate_structured_paper_summary(chunks, summary_length="Detailed")

    assert detailed_res["sections_available"] >= 9
    assert len(detailed_res["detailed_summary"].split()) >= len(short_res["short_summary"].split())

    by_key = {s["key"]: s for s in detailed_res["sections"]}
    assert by_key["dataset_description"]["available"] is True
    assert 6 in by_key["dataset_description"]["source_pages"]
    assert any(tok in by_key["dataset_description"]["summary"] for tok in ("CICIDS-2017", "UNSW-NB15", "185000"))

    assert by_key["technologies_and_algorithms_used"]["available"] is True
    assert 5 in by_key["technologies_and_algorithms_used"]["source_pages"]

    assert by_key["experimental_results"]["available"] is True
    assert 7 in by_key["experimental_results"]["source_pages"]
    assert any(metric in by_key["experimental_results"]["summary"] for metric in ("96.4", "0.958", "78%"))

    assert by_key["research_limitations"]["available"] is True
    assert 9 in by_key["research_limitations"]["source_pages"]

    assert by_key["future_research_directions"]["available"] is True
    assert 10 in by_key["future_research_directions"]["source_pages"]

    # Test SQLite summary history CRUD on isolated temp DB
    db_file = tmp_path / "test_summary_hist.db"
    init_db(db_file)
    doc_id = create_document(
        filename=pdf_path.name,
        file_hash="abc123stage3",
        file_path=str(pdf_path),
        file_size_bytes=pdf_path.stat().st_size,
        db_path=db_file,
    )
    mark_document_processed(
        document_id=doc_id,
        page_count=10,
        word_count=sum(p.word_count for p in pages),
        chunks=chunks,
        db_path=db_file,
    )

    keywords = [{"keyword": "intrusion detection", "score": 0.89}, {"keyword": "MobileNetV3", "score": 0.84}]
    h1 = save_summary_history(
        document_id=doc_id,
        summary_length="Short",
        short_summary=short_res["short_summary"],
        detailed_summary=short_res["detailed_summary"],
        structured_sections=short_res["sections"],
        keywords=keywords,
        model_name=short_res["model_name"],
        db_path=db_file,
    )
    h2 = save_summary_history(
        document_id=doc_id,
        summary_length="Detailed",
        short_summary=detailed_res["short_summary"],
        detailed_summary=detailed_res["detailed_summary"],
        structured_sections=detailed_res["sections"],
        keywords=keywords,
        model_name=detailed_res["model_name"],
        db_path=db_file,
    )

    history = list_summary_history(document_id=doc_id, db_path=db_file)
    assert len(history) == 2
    assert history[0]["id"] == h2
    assert history[0]["summary_length"] == "Detailed"
    assert len(history[0]["structured_sections"]) == 11

    latest = get_latest_structured_summary(doc_id, db_path=db_file)
    assert latest is not None and latest["id"] == h2

    delete_summary_history_entry(h1, db_path=db_file)
    assert len(list_summary_history(document_id=doc_id, db_path=db_file)) == 1

    # Test PDF and DOCX report generation
    doc_meta = {
        "filename": pdf_path.name,
        "status": "Processed",
        "page_count": 10,
        "word_count": 400,
        "chunk_count": len(chunks),
        "uploaded_at": "2026-11-29 12:00:00",
        "processed_at": "2026-11-29 12:00:05",
    }
    report_payload = {
        "summary_length": "Detailed",
        "short_summary": detailed_res["short_summary"],
        "detailed_summary": detailed_res["detailed_summary"],
        "structured_sections": detailed_res["sections"],
        "keywords": keywords,
        "model_name": detailed_res["model_name"],
    }
    pdf_bytes = build_research_pdf_bytes(doc_meta, report_payload, [])
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500

    docx_bytes = build_research_docx_bytes(doc_meta, report_payload, [])
    parsed_doc = DocxDocument(BytesIO(docx_bytes))
    full_docx_text = "\n".join(p.text for p in parsed_doc.paragraphs)
    assert "Structured Research Paper Breakdown" in full_docx_text
    assert "1. Abstract Summary" in full_docx_text
    assert "11. Future Research Directions" in full_docx_text
    assert "Page 6" in full_docx_text


def test_title_separation_abstract_paragraph_formatting_modes_and_roundtrip_exports():
    """Verify title separation from Abstract, Short/Medium/Detailed formatting, hallucination guard, and PDF/DOCX text."""
    from pypdf import PdfReader
    from src.nlp.structured_summarizer import _format_paragraphs, _has_hallucinated_entities

    fused_chunks = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "Neural Telemetry Monitoring for Edge Networks Abstract "
                "This study evaluates federated anomaly models across smart grid nodes with low uplink bandwidth c onsumption. "
                "Existing cloud pipelines miss real-time faults and struggle with latency bottlenecks. "
                "Our proposed framework deploys INT8 quantized inference layers on local gateways. "
                "Experimental evaluation on real telemetry achieves 95.4% accuracy and 0.941 F1 score."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 2,
            "content": (
                "Conclusion\n"
                "In conclusion, on- node edge inference cuts uplink bandwidth c onsumption dramatically. "
                "Future Work\n"
                "In future work, we plan to validate across live utility feeders."
            ),
        },
    ]

    short_r = generate_structured_paper_summary(fused_chunks, summary_length="Short")
    med_r = generate_structured_paper_summary(fused_chunks, summary_length="Medium")
    det_r = generate_structured_paper_summary(fused_chunks, summary_length="Detailed")

    for res in (short_r, med_r, det_r):
        assert res["paper_title"] == "Neural Telemetry Monitoring for Edge Networks"
        abs_sec = next(s for s in res["sections"] if s["key"] == "abstract_summary")
        assert abs_sec["available"] is True
        assert 1 in abs_sec["source_pages"]
        assert "neural telemetry monitoring for edge networks" not in abs_sec["summary"].lower()
        assert "c onsumption" not in abs_sec["summary"]
        assert "on- node" not in abs_sec["summary"]

    # Paragraph formatter splits 3+ sentences in Medium/Detailed modes with blank lines while keeping Short compact
    multi_sent = "Sentence one explains the problem. Sentence two presents the method. Sentence three reports 95.4% accuracy."
    assert "\n\n" not in _format_paragraphs(multi_sent, "Short")
    assert "\n\n" in _format_paragraphs(multi_sent, "Medium")

    # Hallucinated acronym guard catches invented uppercase tokens absent from source evidence
    assert _has_hallucinated_entities("Resilient against AR/VR attacks.", ["Resilient against IoT attacks."]) is True
    assert _has_hallucinated_entities("Resilient against IoT attacks.", ["Resilient against IoT attacks."]) is False

    # Verify PDF and DOCX downloads both preserve Paper Title and section/page formatting cleanly
    doc_meta = {
        "filename": "edge_telemetry.pdf",
        "status": "Processed",
        "page_count": 2,
        "word_count": 120,
        "chunk_count": 2,
        "uploaded_at": "2026-11-29 12:30:00",
        "processed_at": "2026-11-29 12:30:02",
    }
    payload = {
        "paper_title": det_r["paper_title"],
        "summary_length": "Detailed",
        "short_summary": det_r["short_summary"],
        "detailed_summary": det_r["detailed_summary"],
        "structured_sections": det_r["sections"],
        "keywords": [{"keyword": "telemetry", "score": 0.92}],
        "model_name": det_r["model_name"],
    }
    pdf_bytes = build_research_pdf_bytes(doc_meta, payload, [])
    pdf_reader = PdfReader(BytesIO(pdf_bytes))
    pdf_text = "\n".join(pg.extract_text() or "" for pg in pdf_reader.pages)
    assert "Neural Telemetry Monitoring for Edge Networks" in pdf_text
    assert "1. Abstract Summary" in pdf_text
    assert "Source Pages: Page 1" in pdf_text

    docx_bytes = build_research_docx_bytes(doc_meta, payload, [])
    dx = DocxDocument(BytesIO(docx_bytes))
    dx_text = "\n".join(p.text for p in dx.paragraphs)
    assert "Neural Telemetry Monitoring for Edge Networks" in dx_text
    assert "1. Abstract Summary" in dx_text
    assert "Source Pages: Page 1" in dx_text
