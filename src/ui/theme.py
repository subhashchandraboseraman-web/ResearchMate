"""Theme injection, sidebar navigation, and session state helpers."""

import streamlit as st

from config.settings import APP_SUBTITLE, APP_TITLE, NAV_PAGES, STYLES_PATH
from src.database.repositories import get_dashboard_stats
from src.nlp.engine_status import check_dependencies

NAV_ICONS = {
    "Dashboard": "📊",
    "Upload Research Paper": "📄",
    "AI Summarization": "📝",
    "Paper Comparison": "⚖️",
    "Ask ResearchMate": "💬",
    "Semantic Search": "🔍",
    "Research History": "🗂️",
    "Settings": "⚙️",
}


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "current_page" not in st.session_state or st.session_state.current_page not in NAV_PAGES:
        st.session_state.current_page = "Dashboard"
    if "selected_doc_id" not in st.session_state:
        st.session_state.selected_doc_id = None


def navigate_to(page_name: str, doc_id: int | None = None) -> None:
    """Switch active page cleanly and optionally focus a document ID."""
    if page_name in NAV_PAGES:
        st.session_state.current_page = page_name
    if doc_id is not None:
        st.session_state.selected_doc_id = doc_id
    st.rerun()


def inject_custom_css() -> None:
    """Load and inject assets/styles.css into the Streamlit page."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar() -> str:
    """Render the deep-navy sidebar navigation and live system status."""
    init_session_state()
    stats = get_dashboard_stats()
    deps = check_dependencies()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rm-brand-card">
                <div class="rm-brand-title">📘 {APP_TITLE}</div>
                <div class="rm-brand-sub">{APP_SUBTITLE}</div>
            </div>
            <div class="rm-nav-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        for page in NAV_PAGES:
            icon = NAV_ICONS.get(page, "•")
            is_active = st.session_state.current_page == page
            if st.button(
                f"{icon}  {page}",
                key=f"nav_{page}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    navigate_to(page)

        nlp_ok = all(deps[k] for k in ("transformers", "sentence_transformers", "faiss", "torch"))
        pdf_label = "PyMuPDF" if deps.get("pymupdf") else ("pypdf Fallback" if deps.get("pypdf") else "Missing")

        st.markdown(
            f"""
            <div class="rm-sidebar-status">
                <div style="font-weight:700; color:#BAE6FD; margin-bottom:0.45rem;">
                    Workspace Status
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                    <span>Papers Indexed</span>
                    <strong>{stats['processed_documents']} / {stats['total_documents']}</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                    <span>Stored Chunks</span>
                    <strong>{stats['total_chunks']}</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                    <span>PDF Extractor</span>
                    <strong>{pdf_label}</strong>
                </div>
                <div style="display:flex; justify-content:space-between;">
                    <span>AI / FAISS Stack</span>
                    <strong>{'Ready' if nlp_ok else 'Pending Setup'}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.current_page
