"""Reusable UI components for ResearchMate pages."""

from html import escape
from typing import Dict, List

import streamlit as st


def render_page_header(title: str, subtitle: str, icon: str = "") -> None:
    """Render a consistent white-and-navy section header card."""
    prefix = f"{escape(icon)} " if icon else ""
    st.markdown(
        f"""
        <div class="rm-page-header">
            <h2>{prefix}{escape(title)}</h2>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, foot: str, icon: str) -> None:
    """Render an elevated dashboard metric card."""
    st.markdown(
        f"""
        <div class="rm-kpi-card">
            <div class="rm-kpi-top">
                <span class="rm-kpi-label">{escape(label)}</span>
                <span class="rm-kpi-icon">{escape(icon)}</span>
            </div>
            <div class="rm-kpi-value">{escape(str(value))}</div>
            <div class="rm-kpi-foot">{escape(foot)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return styled HTML badge for document status."""
    norm = (status or "").strip().lower()
    if norm == "processed":
        cls = "rm-badge-success"
    elif norm == "failed":
        cls = "rm-badge-error"
    else:
        cls = "rm-badge-warn"
    return f'<span class="rm-badge {cls}">{escape(status)}</span>'


def render_empty_state(title: str, message: str, icon: str = "📄") -> None:
    """Render an academic empty-state prompt without fake placeholder data."""
    st.markdown(
        f"""
        <div class="rm-empty-state">
            <div style="font-size:2rem; margin-bottom:0.4rem;">{escape(icon)}</div>
            <div style="font-weight:700; font-size:1.05rem; color:#0B1E3D; margin-bottom:0.3rem;">
                {escape(title)}
            </div>
            <div style="font-size:0.9rem; color:#475569; max-width:540px; margin:0 auto;">
                {escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_keyword_pills(keywords: List[Dict]) -> None:
    """Render extracted keywords as light-blue/navy pill badges."""
    if not keywords:
        return
    pills = "".join(
        f'<span class="rm-keyword-pill">{escape(str(k["keyword"]))} '
        f'<span style="opacity:0.65; font-size:0.75rem;">({k["score"]:.2f})</span></span>'
        for k in keywords
    )
    st.markdown(f'<div class="rm-keyword-wrap">{pills}</div>', unsafe_allow_html=True)


def render_dependency_warning(missing_items: List[str], feature_name: str) -> None:
    """Display an honest warning when optional ML libraries are not yet installed."""
    joined = ", ".join(missing_items)
    st.warning(
        f"**{feature_name}** requires the following Python packages that are not yet installed "
        f"in this environment: `{joined}`. Install them with `pip install -r requirements.txt` "
        "to enable live AI inference (no dummy/fake AI outputs are generated)."
    )
