"""Dashboard page: Welcome banner, real SQLite metrics, quick actions, and recent papers."""

from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database.repositories import get_dashboard_stats, list_documents
from src.ingestion.pdf_loader import format_file_size
from src.ui.components import render_empty_state, render_kpi_card, status_badge_html
from src.ui.theme import navigate_to


def render_dashboard_page() -> None:
    """Render the main ResearchMate academic dashboard."""
    stats = get_dashboard_stats()
    recent_docs = list_documents(limit=6)

    st.markdown(
        """
        <div class="rm-hero">
            <div class="rm-hero-badge">Academic AI Research Assistant</div>
            <h1>Welcome to ResearchMate</h1>
            <p>
                Upload multi-page PDF research papers, generate structured summaries &amp; keywords,
                perform semantic search, and ask context-grounded questions with verified source page numbers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Real KPI metrics queried directly from SQLite
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        render_kpi_card(
            "Documents Uploaded",
            stats["total_documents"],
            f"{stats['processed_documents']} processed",
            "📚",
        )
    with col2:
        render_kpi_card(
            "Summaries Generated",
            stats["total_summaries"],
            "Short & detailed briefs",
            "📝",
        )
    with col3:
        render_kpi_card(
            "Questions Answered",
            stats["total_questions"],
            "Saved in Q&A history",
            "💬",
        )
    with col4:
        render_kpi_card(
            "Pages Indexed",
            stats["total_pages"],
            f"{stats['total_chunks']} text chunks",
            "📑",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Quick Action Buttons
    st.markdown('<div class="rm-card-title">Quick Actions</div>', unsafe_allow_html=True)
    qa1, qa2, qa3, qa4 = st.columns(4, gap="small")
    with qa1:
        if st.button("📄 Upload Research Paper", type="primary", width="stretch"):
            navigate_to("Upload Research Paper")
    with qa2:
        if st.button("📝 AI Summarization", width="stretch"):
            navigate_to("AI Summarization")
    with qa3:
        if st.button("💬 Ask ResearchMate", width="stretch"):
            navigate_to("Ask ResearchMate")
    with qa4:
        if st.button("🔍 Semantic Search", width="stretch"):
            navigate_to("Semantic Search")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Recent Research Papers & Real Workspace Analytics
    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        st.markdown('<div class="rm-card-title">Recent Research Papers</div>', unsafe_allow_html=True)
        if not recent_docs:
            render_empty_state(
                "No Research Papers Uploaded Yet",
                "Upload your first PDF paper to see extracted page counts, processing status, and quick study actions here.",
                icon="📤",
            )
        else:
            for doc in recent_docs:
                badge = status_badge_html(doc["status"])
                size_label = format_file_size(doc["file_size_bytes"])
                st.markdown(
                    f"""
                    <div class="rm-card" style="padding: 0.95rem 1.1rem; margin-bottom: 0.65rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">
                            <div style="font-weight:700; color:#0B1E3D; font-size:0.95rem;">
                                📄 {escape(doc['filename'])}
                            </div>
                            {badge}
                        </div>
                        <div style="color:#475569; font-size:0.82rem; margin-top:0.4rem;">
                            Uploaded: {escape(doc['uploaded_at'])} &nbsp;•&nbsp;
                            Size: {size_label} &nbsp;•&nbsp;
                            Pages: {doc['page_count']} &nbsp;•&nbsp;
                            Chunks: {doc['chunk_count']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right_col:
        st.markdown('<div class="rm-card-title">Document Chunk Distribution</div>', unsafe_allow_html=True)
        processed_docs = [d for d in recent_docs if d["status"] == "Processed"]
        if not processed_docs:
            render_empty_state(
                "Analytics Awaiting Documents",
                "Real page and chunk statistics appear here automatically after you process at least one PDF.",
                icon="📊",
            )
        else:
            df = pd.DataFrame(
                [
                    {
                        "Paper": d["filename"][:22] + ("..." if len(d["filename"]) > 22 else ""),
                        "Pages": d["page_count"],
                        "Chunks": d["chunk_count"],
                    }
                    for d in processed_docs
                ]
            )
            fig = px.bar(
                df,
                x="Paper",
                y=["Pages", "Chunks"],
                barmode="group",
                color_discrete_sequence=["#0B1E3D", "#38BDF8"],
            )
            fig.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                legend=dict(title_text="", font=dict(color="#0F172A")),
                xaxis=dict(color="#0F172A", tickfont=dict(color="#0F172A")),
                yaxis=dict(color="#0F172A", tickfont=dict(color="#0F172A"), gridcolor="#E2E8F0"),
                height=300,
                font=dict(color="#0F172A", size=12),
            )
            st.plotly_chart(fig, width="stretch")
