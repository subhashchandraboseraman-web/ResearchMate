"""Central configuration and default settings for ResearchMate."""

import os
from pathlib import Path

# Use standard HTTPS downloads instead of hf_xet CAS reconstruction for reliability on Windows
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
FAISS_DIR = DATA_DIR / "faiss_indexes"
REPORTS_DIR = DATA_DIR / "reports"
DB_PATH = DATA_DIR / "researchmate.db"
ASSETS_DIR = BASE_DIR / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"

APP_TITLE = "ResearchMate"
APP_SUBTITLE = "AI-Powered Research Paper Summarization & Question Answering"

NAV_PAGES = [
    "Dashboard",
    "Upload Research Paper",
    "AI Summarization",
    "Paper Comparison",
    "Ask ResearchMate",
    "Semantic Search",
    "Research History",
    "Settings",
]

DEFAULT_SETTINGS = {
    "chunk_size_words": 350,
    "chunk_overlap_words": 60,
    "top_k_results": 4,
    "similarity_threshold": 0.30,
    "search_similarity_threshold": 0.30,
    "summarization_model": "sshleifer/distilbart-cnn-6-6",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "qa_model": "google/flan-t5-base",
}


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, UPLOADS_DIR, FAISS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
