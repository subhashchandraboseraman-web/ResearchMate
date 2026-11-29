"""Research History page: Uploaded documents, dates, statuses, and PDF report download."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.database.repositories import (
    delete_document,
    get_latest_structured_summary,
    get_summary_for_document,
    list_documents,
    list_qa_history_for_report,
)
from src.ingestion.pdf_loader import format_file_size, remove_uploaded_pdf_safe
from src.nlp.vector_store import delete_document_index
from src.reports.pdf_report import build_research_pdf_bytes
from src.ui.components import render_empty_state, render_page_header, status_badge_html
from src.ui.theme import navigate_to


def render_history_page() -> None:
    """Render the Research History and PDF Report Export page."""
    render_page_header(
        "Research History",
        "Review all previously uploaded documents, upload timestamps, processing statuses, and export PDF reports.",
        icon="🗂️",
    )

    docs = list_documents()
    if not docs:
        render_empty_state(
            "No Research History Yet",
            "Uploaded research papers, processing status logs, and downloadable PDF reports will appear here.",
            icon="🗂️",
        )
        if st.button("📄 Upload Your First Paper", type="primary"):
            navigate_to("Upload Research Paper")
        return

    # Summary table overview
    table_df = pd.DataFrame(
        [
            {
                "ID": d["id"],
                "Document Name": d["filename"],
                "Upload Date": d["uploaded_at"],
                "Status": d["status"],
                "Pages": d["page_count"],
                "Words": d["word_count"],
                "Chunks": d["chunk_count"],
                "Size": format_file_size(d["file_size_bytes"]),
            }
            for d in docs
        ]
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="rm-card-title">Document Actions &amp; PDF Report Export</div>', unsafe_allow_html=True)

    for doc in docs:
        badge = status_badge_html(doc["status"])
        st.markdown(
            f"""
            <div class="rm-card" style="padding:1rem 1.15rem; margin-bottom:0.75rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div style="font-weight:700; color:#0B1E3D; font-size:0.98rem;">
                        📄 {escape(doc['filename'])}
                    </div>
                    {badge}
                </div>
                <div style="color:#475569; font-size:0.84rem; margin-top:0.35rem;">
                    Uploaded: {escape(doc['uploaded_at'])} &nbsp;•&nbsp;
                    Pages: {doc['page_count']} &nbsp;•&nbsp;
                    Words: {doc['word_count']} &nbsp;•&nbsp;
                    Size: {format_file_size(doc['file_size_bytes'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if doc["status"] == "Failed" and doc.get("error_message"):
            st.error(f"Processing error: {doc['error_message']}")

        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.4, 0.9])
        with c1:
            if st.button(
                "📝 Summarize",
                key=f"hist_sum_{doc['id']}",
                disabled=doc["status"] != "Processed",
                width="stretch",
            ):
                navigate_to("AI Summarization", doc_id=doc["id"])
        with c2:
            if st.button(
                "💬 Ask Q&A",
                key=f"hist_qa_{doc['id']}",
                disabled=doc["status"] != "Processed",
                width="stretch",
            ):
                navigate_to("Ask ResearchMate", doc_id=doc["id"])
        with c3:
            summary_data = get_summary_for_document(doc["id"])
            latest_struct = get_latest_structured_summary(doc["id"])
            if summary_data and latest_struct:
                summary_data["structured_sections"] = latest_struct.get("structured_sections", [])
                summary_data["summary_length"] = latest_struct.get("summary_length")
                summary_data["paper_title"] = latest_struct.get("paper_title", "")
            qa_entries = list_qa_history_for_report(
                document_id=doc["id"], filename=doc["filename"], limit=30
            )
            pdf_bytes = build_research_pdf_bytes(doc, summary_data, qa_entries)
            report_name = f"ResearchMate_Report_{Path(doc['filename']).stem}.pdf"
            st.download_button(
                "⬇️ Download Report PDF",
                data=pdf_bytes,
                file_name=report_name,
                mime="application/pdf",
                key=f"hist_dl_{doc['id']}",
                width="stretch",
            )
        with c4:
            if st.button("🗑️ Delete", key=f"hist_del_{doc['id']}", width="stretch"):
                file_path = delete_document(doc["id"])
                delete_document_index(doc["id"])
                remove_uploaded_pdf_safe(file_path)
                st.rerun()
