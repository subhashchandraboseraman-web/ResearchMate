"""Settings page: Chunking, retrieval thresholds, model configuration, and health check."""

import pandas as pd
import streamlit as st

from config.settings import DB_PATH, DEFAULT_SETTINGS
from src.database.repositories import get_all_settings, update_settings
from src.nlp.engine_status import check_dependencies
from src.ui.components import render_page_header


def render_settings_page() -> None:
    """Render the configurable Settings and System Diagnostics page."""
    render_page_header(
        "Settings",
        "Configure text chunking, semantic retrieval guardrails, Hugging Face model IDs, and inspect system health.",
        icon="⚙️",
    )

    current = get_all_settings()

    with st.form("settings_form"):
        st.markdown('<div class="rm-card-title">Chunking &amp; Retrieval Parameters</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            chunk_size = st.number_input(
                "Chunk Size (words)",
                min_value=100,
                max_value=800,
                value=int(current.get("chunk_size_words", 350)),
                step=25,
            )
            top_k = st.number_input(
                "Top-K Retrieved Passages",
                min_value=1,
                max_value=12,
                value=int(current.get("top_k_results", 4)),
                step=1,
            )
        with c2:
            chunk_overlap = st.number_input(
                "Chunk Overlap (words)",
                min_value=0,
                max_value=200,
                value=int(current.get("chunk_overlap_words", 60)),
                step=10,
            )
            sim_threshold = st.slider(
                "Q&A Minimum Similarity Threshold (Anti-Hallucination Gate)",
                min_value=0.10,
                max_value=0.80,
                value=float(current.get("similarity_threshold", 0.30)),
                step=0.05,
                help="Queries below this cosine similarity score return 'Insufficient evidence' instead of guessing.",
            )
            search_sim_threshold = st.slider(
                "Semantic Search Minimum Similarity Threshold",
                min_value=0.10,
                max_value=0.80,
                value=float(current.get("search_similarity_threshold", current.get("similarity_threshold", 0.30))),
                step=0.05,
                help="Semantic search passages below this relevance score are filtered out as unrelated.",
            )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="rm-card-title">Local Hugging Face Models (No API Keys Required)</div>', unsafe_allow_html=True)
        sum_model = st.text_input(
            "Summarization Model",
            value=current.get("summarization_model", DEFAULT_SETTINGS["summarization_model"]),
        )
        emb_model = st.text_input(
            "Sentence-BERT Embedding Model",
            value=current.get("embedding_model", DEFAULT_SETTINGS["embedding_model"]),
        )
        qa_model = st.text_input(
            "Context QA Model",
            value=current.get("qa_model", DEFAULT_SETTINGS["qa_model"]),
        )

        btn_save, btn_reset = st.columns([1, 1])
        with btn_save:
            saved_clicked = st.form_submit_button("💾 Save Settings", type="primary", width="stretch")
        with btn_reset:
            reset_clicked = st.form_submit_button("↩️ Reset Defaults", width="stretch")

    if saved_clicked:
        if chunk_overlap >= chunk_size:
            st.error("Chunk overlap must be strictly smaller than chunk size.")
        else:
            update_settings(
                {
                    "chunk_size_words": chunk_size,
                    "chunk_overlap_words": chunk_overlap,
                    "top_k_results": top_k,
                    "similarity_threshold": round(sim_threshold, 2),
                    "search_similarity_threshold": round(search_sim_threshold, 2),
                    "summarization_model": sum_model.strip(),
                    "embedding_model": emb_model.strip(),
                    "qa_model": qa_model.strip(),
                }
            )
            st.success("Settings saved to SQLite database.")

    if reset_clicked:
        update_settings(DEFAULT_SETTINGS)
        st.info("Default settings restored.")
        st.rerun()

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="rm-card-title">System &amp; Dependency Diagnostics</div>', unsafe_allow_html=True)

    deps = check_dependencies()
    diag_rows = [
        {"Component": "PyMuPDF (fitz) — Primary PDF Extraction", "Status": "Ready" if deps["pymupdf"] else "Fallback (pypdf)" if deps.get("pypdf") else "Missing"},
        {"Component": "Hugging Face Transformers — Summarization & QA", "Status": "Installed" if deps["transformers"] else "Missing"},
        {"Component": "Sentence-BERT (sentence-transformers)", "Status": "Installed" if deps["sentence_transformers"] else "Missing"},
        {"Component": "FAISS (faiss-cpu) — Vector Search", "Status": "Installed" if deps["faiss"] else "Missing"},
        {"Component": "PyTorch Runtime", "Status": "Installed" if deps["torch"] else "Missing"},
        {"Component": "ReportLab — PDF Report Export", "Status": "Installed" if deps["reportlab"] else "Missing"},
        {"Component": "python-docx — Word DOCX Report Export", "Status": "Installed" if deps.get("docx") else "Missing"},
        {"Component": "Plotly — Dashboard Charts", "Status": "Installed" if deps["plotly"] else "Missing"},
        {"Component": f"SQLite Database ({DB_PATH.name})", "Status": "Connected" if DB_PATH.exists() else "Pending"},
    ]
    st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)
