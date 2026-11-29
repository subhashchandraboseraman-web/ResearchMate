"""Shared error-formatting helpers for NLP model loading and inference."""

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def format_model_load_error(model_name: str, component: str, exc: Exception) -> RuntimeError:
    """Return a clear, user-friendly RuntimeError when a model fails to download or load."""
    detail = str(exc).strip() or type(exc).__name__
    return RuntimeError(
        f"Failed to load {component} model '{model_name}'. "
        "Please verify your internet connection for first-time Hugging Face download, "
        "check that the model ID in Settings is valid, and ensure sufficient disk space/RAM. "
        f"Underlying error: {detail}"
    )
