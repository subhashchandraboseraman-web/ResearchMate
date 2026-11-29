"""Upload Research Paper page: drag-and-drop PDF upload, details, and PyMuPDF processing."""

from pathlib import Path
from typing import List

import streamlit as st

from src.database.repositories import (
    create_document,
    get_all_settings,
    get_chunks_for_document,
    get_document_by_hash,
    mark_document_failed,
    mark_document_processed,
)
from src.ingestion.chunker import chunk_extracted_pages
from src.ingestion.pdf_loader import (
    compute_sha256,
    format_file_size,
    remove_uploaded_pdf_safe,
    save_uploaded_pdf,
    validate_pdf_bytes,
)
from src.ingestion.text_extractor import (
    assess_extraction_quality,
    extract_pages_with_pymupdf,
    inspect_pdf_page_count,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.vector_store import build_document_index
from src.ui.components import render_empty_state, render_page_header
from src.ui.theme import navigate_to


def _process_single_pdf(uploaded_file, settings: dict) -> bool:
    """Validate, save, extract, chunk, and optionally vector-index one PDF file."""
    file_bytes = uploaded_file.getvalue()
    is_valid, err_msg = validate_pdf_bytes(file_bytes)
    if not is_valid:
        st.error(f"**{uploaded_file.name}**: {err_msg}")
        return False

    file_hash = compute_sha256(file_bytes)
    existing = get_document_by_hash(file_hash)
    if existing and existing["status"] == "Processed":
        st.info(
            f"**{uploaded_file.name}** was already uploaded and processed on {existing['processed_at']}."
        )
        return False

    progress = st.progress(0, text=f"Preparing {uploaded_file.name}...")
    doc_id = existing["id"] if existing else None
    saved_path: Path | None = None

    try:
        saved_path = save_uploaded_pdf(uploaded_file.name, file_bytes, file_hash)
        if doc_id is None:
            doc_id = create_document(
                filename=uploaded_file.name,
                file_hash=file_hash,
                file_path=str(saved_path),
                file_size_bytes=len(file_bytes),
                status="Pending",
            )
        progress.progress(25, text=f"Extracting text with PyMuPDF from {uploaded_file.name}...")

        pages = extract_pages_with_pymupdf(saved_path)
        quality_warnings = assess_extraction_quality(pages)
        if quality_warnings:
            st.session_state.setdefault("upload_quality_warnings", []).extend(
                [f"**{uploaded_file.name}**: {w}" for w in quality_warnings]
            )
        total_words = sum(p.word_count for p in pages)
        progress.progress(55, text="Splitting pages into overlapping chunks...")

        chunk_size = int(settings.get("chunk_size_words", 350))
        overlap = int(settings.get("chunk_overlap_words", 60))
        chunks = chunk_extracted_pages(
            pages, chunk_size_words=chunk_size, overlap_words=overlap
        )

        mark_document_processed(
            document_id=doc_id,
            page_count=len(pages),
            word_count=total_words,
            chunks=chunks,
        )
        progress.progress(80, text="Saved chunks to SQLite. Checking FAISS indexing...")

        deps = check_dependencies()
        if deps["sentence_transformers"] and deps["faiss"] and deps["torch"]:
            build_document_index(
                document_id=doc_id,
                filename=uploaded_file.name,
                chunks=chunks,
                embedding_model=settings.get(
                    "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                ),
            )
            progress.progress(100, text=f"Completed full processing for {uploaded_file.name}!")
            st.success(
                f"**{uploaded_file.name}** processed ({len(pages)} pages, {len(chunks)} chunks) and indexed in FAISS."
            )
        else:
            progress.progress(100, text=f"Text extracted & saved for {uploaded_file.name}.")
            st.success(
                f"**{uploaded_file.name}** extracted and saved ({len(pages)} pages, {len(chunks)} chunks). "
                "Install `sentence-transformers` and `faiss-cpu` to build semantic search vectors."
            )

        st.session_state.selected_doc_id = doc_id
        return True
    except Exception as exc:
        progress.empty()
        if saved_path is not None:
            remove_uploaded_pdf_safe(str(saved_path))
        if doc_id is not None:
            mark_document_failed(doc_id, str(exc))
        st.error(f"Failed to process **{uploaded_file.name}**: {exc}")
        return False


def render_upload_page() -> None:
    """Render the Upload Research Paper page."""
    render_page_header(
        "Upload Research Paper",
        "Drag and drop one or more academic PDFs, inspect file details, and extract page-level text.",
        icon="📄",
    )

    deps = check_dependencies()
    if not deps["pymupdf"] and deps.get("pypdf"):
        st.info(
            "Using pure-Python **pypdf** extractor on this machine (PyMuPDF native binary was unavailable/blocked). "
            "Page-level extraction and chunking work normally."
        )
    elif not deps["pymupdf"] and not deps.get("pypdf"):
        st.warning(
            "Neither **PyMuPDF (`fitz`)** nor **`pypdf`** is available in this environment. "
            "Install `pymupdf` or `pypdf` to enable PDF text extraction."
        )

    uploaded_files = st.file_uploader(
        "Drag and drop PDF research papers here",
        type=["pdf"],
        accept_multiple_files=True,
        help="Supports multi-page academic PDFs. No file size limit beyond Streamlit's configured limit.",
    )

    if not uploaded_files:
        render_empty_state(
            "Drop PDF Files Above to Begin",
            "After selecting one or more PDFs, you can review file metadata and click 'Process Document' to extract text and chunks.",
            icon="📥",
        )
        return

    st.markdown('<div class="rm-card-title">Selected PDF File Details</div>', unsafe_allow_html=True)
    for f in uploaded_files:
        raw = f.getvalue()
        page_est = inspect_pdf_page_count(raw)
        col_a, col_b, col_c, col_d = st.columns([2.4, 1, 1, 1.2])
        col_a.markdown(f"**{f.name}**")
        col_b.caption(f"Size: {format_file_size(len(raw))}")
        col_c.caption(f"Pages: {page_est if page_est > 0 else 'N/A'}")
        col_d.caption("Type: application/pdf")

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    btn_col1, btn_col2 = st.columns([1.2, 2.5])
    with btn_col1:
        process_clicked = st.button(
            "⚙️ Process Document",
            type="primary",
            width="stretch",
        )

    if process_clicked:
        settings = get_all_settings()
        st.session_state["upload_quality_warnings"] = []
        any_processed = False
        for pdf_file in uploaded_files:
            if _process_single_pdf(pdf_file, settings):
                any_processed = True
        if any_processed:
            st.session_state["upload_completed_notice"] = True
            st.rerun()

    if st.session_state.pop("upload_completed_notice", False):
        st.success("Document processing complete. Sidebar counters and chunk preview have been updated.")

    for warn_msg in st.session_state.pop("upload_quality_warnings", []):
        st.warning(warn_msg)

    # Show extracted preview if a document was just processed
    selected_id = st.session_state.get("selected_doc_id")
    if selected_id:
        chunks = get_chunks_for_document(selected_id)
        if chunks:
            with st.expander(
                f"Preview Extracted Chunks ({len(chunks)} chunks stored in SQLite)",
                expanded=False,
            ):
                for ch in chunks[:5]:
                    st.markdown(
                        f"**Page {ch['page_number']} • Chunk {ch['chunk_index'] + 1}** "
                        f"({ch['word_count']} words)"
                    )
                    st.write(ch["content"][:450] + ("..." if len(ch["content"]) > 450 else ""))
                    st.divider()

            nav1, nav2 = st.columns(2)
            with nav1:
                if st.button("📝 Go to AI Summarization", width="stretch"):
                    navigate_to("AI Summarization", doc_id=selected_id)
            with nav2:
                if st.button("💬 Ask ResearchMate About This Paper", width="stretch"):
                    navigate_to("Ask ResearchMate", doc_id=selected_id)
