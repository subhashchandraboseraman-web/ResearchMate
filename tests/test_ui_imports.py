"""Smoke tests verifying all Streamlit UI pages and app entry import cleanly."""

import importlib


def test_ui_modules_importable():
    modules = [
        "app",
        "src.ui.theme",
        "src.ui.components",
        "src.ui.pages.dashboard",
        "src.ui.pages.upload",
        "src.ui.pages.summarization",
        "src.ui.pages.comparison",
        "src.ui.pages.chat",
        "src.ui.pages.semantic_search",
        "src.ui.pages.history",
        "src.ui.pages.settings_page",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None
