"""End-to-end Streamlit AppTest verifying navigation, quick actions, and PDF processing."""

from io import BytesIO
from pathlib import Path

from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from config.settings import NAV_PAGES
from src.database.db_manager import init_db
from src.database.repositories import (
    delete_document,
    get_chunks_for_document,
    get_dashboard_stats,
    get_document_by_hash,
    list_documents,
)
from src.ingestion.pdf_loader import compute_sha256
from src.ui.pages.upload import _process_single_pdf


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _build_sample_pdf_bytes() -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, "Abstract: This paper studies retrieval augmented generation for academic PDFs.")
    c.showPage()
    c.drawString(72, 720, "Conclusion: Context grounding reduces hallucinations and cites exact page numbers.")
    c.save()
    return buf.getvalue()


def test_streamlit_navigation_across_all_pages():
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    for page in NAV_PAGES:
        btn_key = f"nav_{page}"
        matching = [b for b in at.sidebar.button if b.key == btn_key]
        assert matching, f"Sidebar button missing for {page}"
        matching[0].click().run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"


def test_dashboard_quick_actions_navigate():
    quick_targets = [
        ("📄 Upload Research Paper", "Upload Research Paper"),
        ("📝 AI Summarization", "AI Summarization"),
        ("💬 Ask ResearchMate", "Ask ResearchMate"),
        ("🔍 Semantic Search", "Semantic Search"),
    ]
    for label, expected_page in quick_targets:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        matches = [b for b in at.main.button if b.label == label]
        assert matches, f"Quick action button missing: {label}"
        matches[0].click().run()
        assert not at.exception
        assert at.session_state["current_page"] == expected_page


def test_pdf_upload_extraction_and_populated_ui_render():
    init_db()
    pdf_bytes = _build_sample_pdf_bytes()
    file_hash = compute_sha256(pdf_bytes)
    created_doc_id = None

    try:
        uploaded = _FakeUploadedFile("smoke_test_paper.pdf", pdf_bytes)
        _process_single_pdf(uploaded, {"chunk_size_words": 50, "chunk_overlap_words": 10})

        doc = get_document_by_hash(file_hash)
        assert doc is not None
        created_doc_id = doc["id"]
        assert doc["status"] == "Processed"
        assert doc["page_count"] == 2
        assert doc["chunk_count"] >= 2

        chunks = get_chunks_for_document(created_doc_id)
        assert len(chunks) >= 2
        assert chunks[0]["page_number"] == 1
        assert chunks[-1]["page_number"] == 2

        stats = get_dashboard_stats()
        assert stats["total_documents"] >= 1
        assert stats["processed_documents"] >= 1

        # Verify all 7 pages render cleanly with a real processed PDF in SQLite
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        assert not at.exception

        for page in NAV_PAGES:
            matching = [b for b in at.sidebar.button if b.key == f"nav_{page}"]
            matching[0].click().run()
            assert not at.exception, f"Populated UI exception on {page}: {at.exception}"
    finally:
        if created_doc_id is not None:
            saved_path = delete_document(created_doc_id)
            if saved_path and Path(saved_path).exists():
                Path(saved_path).unlink()
        assert all(d["file_hash"] != file_hash for d in list_documents())
