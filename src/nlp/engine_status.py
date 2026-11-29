"""Dependency checks verifying modules both exist and load cleanly."""

import importlib
import importlib.util
from functools import lru_cache
from typing import Dict


@lru_cache(maxsize=16)
def _can_import(module_name: str) -> bool:
    if importlib.util.find_spec(module_name) is None:
        return False
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def check_dependencies() -> Dict[str, bool]:
    """Check whether required libraries can be imported cleanly."""
    from src.ingestion.text_extractor import is_ocr_available

    modules = {
        "pymupdf": "fitz",
        "pypdf": "pypdf",
        "transformers": "transformers",
        "sentence_transformers": "sentence_transformers",
        "faiss": "faiss",
        "torch": "torch",
        "sentencepiece": "sentencepiece",
        "reportlab": "reportlab",
        "docx": "docx",
        "plotly": "plotly",
    }
    status = {label: _can_import(mod) for label, mod in modules.items()}
    status["ocr"] = is_ocr_available()
    return status


def is_nlp_ready() -> bool:
    """Return True only when all core NLP libraries load cleanly."""
    deps = check_dependencies()
    return all(
        deps[k] for k in ("transformers", "sentence_transformers", "faiss", "torch")
    )
