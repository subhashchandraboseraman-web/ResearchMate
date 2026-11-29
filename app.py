"""ResearchMate Streamlit Application Entry Point."""

import streamlit as st

from config.settings import APP_TITLE, ensure_directories
from src.database.db_manager import init_db
from src.ui.pages.chat import render_chat_page
from src.ui.pages.comparison import render_comparison_page
from src.ui.pages.dashboard import render_dashboard_page
from src.ui.pages.history import render_history_page
from src.ui.pages.semantic_search import render_semantic_search_page
from src.ui.pages.settings_page import render_settings_page
from src.ui.pages.summarization import render_summarization_page
from src.ui.pages.upload import render_upload_page
from src.ui.theme import inject_custom_css, render_sidebar

st.set_page_config(
    page_title=f"{APP_TITLE} — AI Research Paper Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Initialize storage, apply styling, and route to the selected page."""
    ensure_directories()
    init_db()
    inject_custom_css()

    active_page = render_sidebar()

    page_router = {
        "Dashboard": render_dashboard_page,
        "Upload Research Paper": render_upload_page,
        "AI Summarization": render_summarization_page,
        "Paper Comparison": render_comparison_page,
        "Ask ResearchMate": render_chat_page,
        "Semantic Search": render_semantic_search_page,
        "Research History": render_history_page,
        "Settings": render_settings_page,
    }
    page_router.get(active_page, render_dashboard_page)()


if __name__ == "__main__":
    main()
