"""Ask ResearchMate page: Context-restricted AI chatbot with source page references."""

from html import escape

import streamlit as st

from src.database.repositories import (
    clear_qa_history,
    get_all_settings,
    get_chunks_for_document,
    list_documents,
    list_qa_history,
    save_qa_entry,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.qa_engine import answer_question_from_context
from src.ui.components import (
    render_dependency_warning,
    render_empty_state,
    render_page_header,
)
from src.ui.theme import navigate_to


def _render_chat_entry(entry: dict, is_latest: bool = False) -> None:
    """Render one user question and AI response bubble with source pages and supporting passages."""
    st.markdown(
        f"""
        <div class="rm-chat-user">
            <div class="rm-chat-meta">You • Scope: {escape(entry['scope_label'])}</div>
            <div>{escape(entry['question'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    grounded = bool(entry.get("is_grounded", 0))
    status_pill = (
        '<span class="rm-badge rm-badge-success">Grounded in Document</span>'
        if grounded
        else '<span class="rm-badge rm-badge-warn">Insufficient / Unverified</span>'
    )
    st.markdown(
        f"""
        <div class="rm-chat-ai">
            <div class="rm-chat-meta" style="display:flex; justify-content:space-between; align-items:center;">
                <span>📘 ResearchMate AI</span>
                {status_pill}
            </div>
            <div style="line-height:1.6; white-space:pre-wrap;">{escape(entry['answer'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sources = entry.get("sources") or []
    if sources:
        with st.expander(
            f"📌 Source Page References & Supporting Passages ({len(sources)})",
            expanded=bool(is_latest and grounded),
        ):
            for src in sources:
                st.markdown(
                    f"**{src.get('filename', 'Document')} — Page {src.get('page_number', '?')}** "
                    f"(Similarity: `{src.get('score', 0):.3f}`)"
                )
                if src.get("excerpt"):
                    st.caption(f"Supporting passage: {src['excerpt']}")

    debug = entry.get("debug") or {}
    if debug and debug.get("retrieved_chunks"):
        with st.expander("🛠️ RAG Retrieval Debug Info", expanded=False):
            st.markdown(f"**User Question:** {debug.get('question', entry['question'])}")
            primary_docs = debug.get("primary_documents") or []
            primary_note = f" | Primary Docs: `{', '.join(primary_docs)}`" if primary_docs else ""
            st.caption(
                f"Embedding Model: `{debug.get('embedding_model', 'N/A')}` | "
                f"QA Model: `{debug.get('qa_model', 'N/A')}` | "
                f"Similarity Threshold: `{debug.get('similarity_threshold', 0.30):.2f}`"
                f"{primary_note}"
            )
            if debug.get("rejection_reason"):
                st.warning(f"Gate Note: {debug['rejection_reason']}")
            for ch in debug["retrieved_chunks"]:
                status_tag = "KEPT" if ch.get("kept") else "BELOW GATE"
                st.markdown(
                    f"**#{ch.get('rank', '?')} [{status_tag}] {ch.get('filename', 'Document')} "
                    f"— Page {ch.get('page_number', '?')} (Chunk {int(ch.get('chunk_index', 0)) + 1})** | "
                    f"Score: `{ch.get('score', 0):.3f}` "
                    f"(FAISS: `{ch.get('faiss_score', 0):.3f}`, Sentence: `{ch.get('sentence_score', 0):.3f}`, "
                    f"Terms: `{ch.get('lexical_hits', 0)}`)"
                )
                st.caption(ch.get("content", "")[:420] + ("..." if len(ch.get("content", "")) > 420 else ""))


def render_chat_page() -> None:
    """Render the Ask ResearchMate chatbot interface."""
    render_page_header(
        "Ask ResearchMate",
        "Ask questions restricted strictly to your uploaded research papers with exact source page numbers.",
        icon="💬",
    )

    processed_docs = list_documents(status_filter="Processed")
    if not processed_docs:
        render_empty_state(
            "No Processed Research Papers Found",
            "Upload and process at least one PDF before asking questions.",
            icon="💬",
        )
        if st.button("📄 Upload Research Paper", type="primary"):
            navigate_to("Upload Research Paper")
        return

    deps = check_dependencies()
    missing = [
        pkg
        for pkg in ("transformers", "sentence_transformers", "faiss", "torch")
        if not deps.get(pkg, False)
    ]
    if missing:
        render_dependency_warning(missing, "Context-Restricted AI Question Answering")

    scope_options = {"All Processed Papers": None}
    for doc in processed_docs:
        scope_options[f"{doc['filename']} ({doc['page_count']} pages)"] = doc["id"]

    top_left, top_right = st.columns([3, 1], vertical_alignment="bottom")
    with top_left:
        selected_scope = st.selectbox("Document Scope", list(scope_options.keys()))
    with top_right:
        if st.button("🗑️ Clear Chat", width="stretch"):
            clear_qa_history()
            st.rerun()

    target_doc_id = scope_options[selected_scope]
    history = list(reversed(list_qa_history(document_id=target_doc_id, limit=40)))

    if not history:
        st.info(
            "Ask a question below (e.g., *'What methodology or dataset was used in this study?'*). "
            "If evidence is missing in the paper, ResearchMate will explicitly say so."
        )
    else:
        for idx, entry in enumerate(history):
            _render_chat_entry(entry, is_latest=(idx == len(history) - 1))

    question = st.chat_input(
        "Ask a question about your uploaded research paper(s)...",
        disabled=bool(missing),
    )

    if question and not missing:
        settings = get_all_settings()
        doc_ids = (
            [target_doc_id]
            if target_doc_id is not None
            else [d["id"] for d in processed_docs]
        )
        chunks_fallback = get_chunks_for_document(target_doc_id)

        with st.spinner("Searching FAISS vectors & generating context-grounded answer..."):
            try:
                result = answer_question_from_context(
                    question=question,
                    document_ids=doc_ids,
                    chunks_fallback=chunks_fallback,
                    top_k=int(settings.get("top_k_results", 4)),
                    similarity_threshold=float(settings.get("similarity_threshold", 0.30)),
                    embedding_model=settings.get(
                        "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                    ),
                    qa_model=settings.get("qa_model", "google/flan-t5-base"),
                )
                save_qa_entry(
                    document_id=target_doc_id,
                    scope_label=selected_scope,
                    question=question,
                    answer=result["answer"],
                    is_grounded=result["is_grounded"],
                    sources=result["sources"],
                    debug_info=result.get("debug"),
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")
