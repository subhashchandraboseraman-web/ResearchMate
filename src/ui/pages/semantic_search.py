"""Semantic Search page: Sentence-BERT + FAISS passage retrieval with page numbers."""

from html import escape

import streamlit as st

from src.database.repositories import (
    get_all_settings,
    get_chunks_for_document,
    list_documents,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.vector_store import semantic_search
from src.ui.components import (
    render_dependency_warning,
    render_empty_state,
    render_page_header,
)
from src.ui.theme import navigate_to


def render_semantic_search_page() -> None:
    """Render the Semantic Document Search workspace."""
    render_page_header(
        "Semantic Search",
        "Search across uploaded papers by concept and meaning using Sentence-BERT embeddings & FAISS.",
        icon="🔍",
    )

    processed_docs = list_documents(status_filter="Processed")
    if not processed_docs:
        render_empty_state(
            "No Indexed Papers Available",
            "Upload and process at least one PDF document before running semantic search.",
            icon="🔍",
        )
        if st.button("📄 Upload Research Paper", type="primary"):
            navigate_to("Upload Research Paper")
        return

    deps = check_dependencies()
    missing = [
        pkg
        for pkg in ("sentence_transformers", "faiss", "torch")
        if not deps.get(pkg, False)
    ]
    if missing:
        render_dependency_warning(missing, "Semantic Document Search (SBERT + FAISS)")

    scope_options = {"All Processed Papers": None}
    for doc in processed_docs:
        scope_options[f"{doc['filename']} ({doc['page_count']} pages)"] = doc["id"]

    settings = get_all_settings()
    default_min_sim = float(
        settings.get(
            "search_similarity_threshold",
            settings.get("similarity_threshold", 0.30),
        )
    )

    with st.form("semantic_search_form"):
        query = st.text_input(
            "Enter search query or research concept",
            placeholder="e.g., transformer attention mechanism evaluation metrics",
        )
        c1, c2, c3, c4 = st.columns([2.0, 0.9, 1.1, 0.9], vertical_alignment="bottom")
        with c1:
            selected_scope = st.selectbox("Search Scope", list(scope_options.keys()))
        with c2:
            top_k = st.number_input("Max Results", min_value=1, max_value=15, value=5)
        with c3:
            min_sim = st.slider(
                "Min Similarity",
                min_value=0.10,
                max_value=0.80,
                value=min(0.80, max(0.10, default_min_sim)),
                step=0.05,
            )
        with c4:
            submitted = st.form_submit_button(
                "🔍 Search",
                type="primary",
                width="stretch",
                disabled=bool(missing),
            )

    if submitted and not missing:
        if not query.strip():
            st.warning("Please enter a search query.")
            return

        target_doc_id = scope_options[selected_scope]
        doc_ids = (
            [target_doc_id]
            if target_doc_id is not None
            else [d["id"] for d in processed_docs]
        )
        chunks_fallback = get_chunks_for_document(target_doc_id)

        with st.spinner("Searching FAISS semantic index..."):
            try:
                results = semantic_search(
                    query=query,
                    document_ids=doc_ids,
                    top_k=int(top_k),
                    embedding_model=settings.get(
                        "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                    ),
                    chunks_fallback=chunks_fallback,
                    min_similarity=float(min_sim),
                    filter_unrelated_docs=(target_doc_id is None),
                )
            except Exception as exc:
                st.error(f"Semantic search failed: {exc}")
                return

        if not results:
            st.info(
                f"No matching passages met the minimum similarity threshold of {min_sim:.2f} "
                f"within {selected_scope}."
            )
            return

        st.markdown(
            f'<div class="rm-card-title">Relevant Passages ({len(results)} found)</div>',
            unsafe_allow_html=True,
        )
        for rank, item in enumerate(results, start=1):
            matched_snippet = item.get("matched_text") or item["content"]
            st.markdown(
                f"""
                <div class="rm-passage-card">
                    <div class="rm-passage-header">
                        <div style="font-weight:700; color:#0B1E3D;">
                            #{rank} &nbsp; 📄 {escape(item['filename'])}
                        </div>
                        <div>
                            <span class="rm-badge rm-badge-navy">Page {item['page_number']}</span>
                            <span class="rm-badge rm-badge-success">Score: {item['score']:.3f}</span>
                        </div>
                    </div>
                    <div style="color:#0F172A; font-weight:600; font-size:0.9rem; margin-bottom:0.35rem;">
                        Matched text: {escape(matched_snippet)}
                    </div>
                    <div style="color:#475569; line-height:1.55; font-size:0.87rem;">
                        {escape(item['content'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
