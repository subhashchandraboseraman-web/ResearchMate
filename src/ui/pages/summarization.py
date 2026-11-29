"""AI Summarization page: Structured 11-section summary, length modes, history, PDF & DOCX export."""

from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database.repositories import (
    delete_summary_history_entry,
    get_all_settings,
    get_chunks_for_document,
    get_summary_for_document,
    list_documents,
    list_qa_history_for_report,
    list_summary_history,
    save_summary_history,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.keyword_extractor import extract_important_keywords
from src.nlp.structured_summarizer import generate_structured_paper_summary
from src.reports.docx_report import build_research_docx_bytes
from src.reports.pdf_report import build_research_pdf_bytes
from src.ui.components import (
    render_dependency_warning,
    render_empty_state,
    render_keyword_pills,
    render_page_header,
)
from src.ui.pages.upload import _process_single_pdf
from src.ui.theme import navigate_to


def _render_structured_section_card(sec: dict) -> None:
    """Render a single numbered research summary card with page-citation status badge."""
    available = bool(sec.get("available"))
    pages = sec.get("source_pages") or []
    page_label = (
        "Pages " + ", ".join(str(p) for p in pages)
        if pages
        else "Source grounded"
    )

    if available:
        badge_html = (
            f'<span style="background:#DCFCE7; color:#166534; padding:0.18rem 0.6rem; '
            f'border-radius:999px; font-size:0.78rem; font-weight:700;">'
            f'📌 {escape(page_label)}</span>'
        )
        border_color = "#1D4ED8"
        text_color = "#1E293B"
    else:
        badge_html = (
            '<span style="background:#F1F5F9; color:#475569; padding:0.18rem 0.6rem; '
            'border-radius:999px; font-size:0.78rem; font-weight:700;">'
            'Not Available in Paper</span>'
        )
        border_color = "#CBD5E1"
        text_color = "#64748B"

    summary_paragraphs = "".join(
        f"<p style='margin:0 0 0.55rem 0;'>{escape(p.strip())}</p>"
        for p in str(sec.get("summary", "") or "").split("\n\n")
        if p.strip()
    )

    st.markdown(
        f"""
        <div class="rm-card" style="border-left: 4px solid {border_color}; padding: 1rem 1.2rem; margin-bottom: 0.7rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.45rem;">
                <div style="font-weight:700; color:#0B1E3D; font-size:1.0rem;">
                    {int(sec.get('number', 0))}. {escape(str(sec.get('title', 'Section')))}
                </div>
                {badge_html}
            </div>
            <div style="color:{text_color}; line-height:1.68; font-size:0.94rem;">
                {summary_paragraphs}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    evidence = sec.get("evidence") or []
    if available and evidence:
        with st.expander(
            f"🔎 Source Excerpts — {sec.get('title', 'Section')} ({len(evidence)})",
            expanded=False,
        ):
            for ev in evidence:
                st.markdown(
                    f"**Page {int(ev.get('page_number', 0))}:** {escape(str(ev.get('text', '')))}"
                )


def render_summarization_page() -> None:
    """Render the Structured AI Summarization, Export, History, and Keyword workspace."""
    render_page_header(
        "AI Summarization",
        "Generate structured 11-section academic summaries with length modes, page citations, history, and PDF/DOCX export.",
        icon="📝",
    )

    # Optional inline PDF upload reusing the unified ingestion pipeline
    with st.expander("📤 Upload & Process a New Research Paper PDF", expanded=False):
        inline_pdf = st.file_uploader(
            "Select a PDF research paper to extract, index, and summarize",
            type=["pdf"],
            accept_multiple_files=False,
            key="sum_inline_pdf_upload",
        )
        if inline_pdf is not None and st.button(
            "⚙️ Process Uploaded PDF", type="primary", key="sum_inline_process_btn"
        ):
            settings = get_all_settings()
            if _process_single_pdf(inline_pdf, settings):
                st.rerun()

    processed_docs = list_documents(status_filter="Processed")
    if not processed_docs:
        render_empty_state(
            "No Processed Research Papers Available",
            "Upload a PDF above or open Upload Research Paper so ResearchMate can summarize its extracted text.",
            icon="📄",
        )
        if st.button("📄 Upload Research Paper", type="primary"):
            navigate_to("Upload Research Paper")
        return

    doc_map = {f"{d['filename']} ({d['page_count']} pages)": d for d in processed_docs}
    labels = list(doc_map.keys())

    default_index = 0
    selected_doc_id = st.session_state.get("selected_doc_id")
    if selected_doc_id is not None:
        for idx, lbl in enumerate(labels):
            if doc_map[lbl]["id"] == selected_doc_id:
                default_index = idx
                break

    sel_col, len_col, btn_col = st.columns([2.0, 1.35, 1.35], vertical_alignment="bottom")
    with sel_col:
        chosen_label = st.selectbox("Select Processed Research Paper", labels, index=default_index)
    selected_doc = doc_map[chosen_label]
    if st.session_state.get("selected_doc_id") != selected_doc["id"]:
        st.session_state.selected_doc_id = selected_doc["id"]
        st.session_state.pop("active_summary_history_id", None)

    with len_col:
        summary_length = st.radio(
            "Summary Length",
            options=["Short", "Medium", "Detailed"],
            index=1,
            horizontal=True,
            key="summary_length_selector",
        )

    deps = check_dependencies()
    missing = [
        pkg
        for pkg in ("transformers", "sentence_transformers", "torch")
        if not deps.get(pkg, False)
    ]

    with btn_col:
        generate_clicked = st.button(
            "✨ Generate Summary & Keywords",
            type="primary",
            width="stretch",
            disabled=bool(missing),
        )

    if missing:
        render_dependency_warning(missing, "AI Summarization & Keyword Extraction")

    if generate_clicked and not missing:
        chunks = get_chunks_for_document(selected_doc["id"])
        settings = get_all_settings()
        sum_model = settings.get("summarization_model", "sshleifer/distilbart-cnn-6-6")
        emb_model = settings.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

        with st.spinner(
            f"Generating structured 11-section ({summary_length}) summary & semantic keywords..."
        ):
            try:
                struct_res = generate_structured_paper_summary(
                    chunks=chunks,
                    summary_length=summary_length,
                    model_name=sum_model,
                    embedding_model=emb_model,
                )
                full_text = "\n".join(c["content"] for c in chunks)
                keywords = extract_important_keywords(
                    full_text,
                    embedding_model=emb_model,
                    top_n=10,
                )
                hist_id = save_summary_history(
                    document_id=selected_doc["id"],
                    summary_length=struct_res["summary_length"],
                    paper_title=struct_res.get("paper_title", ""),
                    short_summary=struct_res["short_summary"],
                    detailed_summary=struct_res["detailed_summary"],
                    structured_sections=struct_res["sections"],
                    keywords=keywords,
                    model_name=struct_res["model_name"],
                )
                st.session_state["active_summary_history_id"] = hist_id
                st.success(
                    f"{summary_length} structured summary ({struct_res['sections_available']}/11 sections grounded) "
                    "and keywords saved to SQLite."
                )
            except Exception as exc:
                st.error(f"Summarization failed: {exc}")

    doc_history = list_summary_history(document_id=selected_doc["id"], limit=25)
    active_hist_id = st.session_state.get("active_summary_history_id")
    active_entry = None
    if doc_history:
        if active_hist_id is not None:
            active_entry = next((h for h in doc_history if h["id"] == active_hist_id), None)
        if active_entry is None:
            active_entry = doc_history[0]

    legacy_saved = get_summary_for_document(selected_doc["id"])

    if not active_entry and not legacy_saved:
        render_empty_state(
            "Summary Not Generated Yet",
            f"Choose a Summary Length above and click 'Generate Summary & Keywords' to analyze {selected_doc['filename']}.",
            icon="✨",
        )
        return

    # Normalize active payload for display and PDF/DOCX export
    if active_entry:
        view_data = {
            "paper_title": active_entry.get("paper_title", ""),
            "summary_length": active_entry.get("summary_length", "Medium"),
            "short_summary": active_entry.get("short_summary", ""),
            "detailed_summary": active_entry.get("detailed_summary", ""),
            "structured_sections": active_entry.get("structured_sections", []),
            "keywords": active_entry.get("keywords") or (legacy_saved or {}).get("keywords", []),
            "model_name": active_entry.get("model_name", "-"),
            "created_at": active_entry.get("created_at", "-"),
        }
    else:
        view_data = {
            "paper_title": "",
            "summary_length": "Standard",
            "short_summary": legacy_saved.get("short_summary", ""),
            "detailed_summary": legacy_saved.get("detailed_summary", ""),
            "structured_sections": [],
            "keywords": legacy_saved.get("keywords", []),
            "model_name": legacy_saved.get("model_name", "-"),
            "created_at": legacy_saved.get("created_at", "-"),
        }

    sections = view_data.get("structured_sections") or []
    avail_count = sum(1 for s in sections if s.get("available"))
    cited_pages = sorted({int(p) for s in sections if s.get("available") for p in (s.get("source_pages") or [])})

    if view_data.get("paper_title"):
        st.markdown(
            f"""
            <div class="rm-card" style="padding:0.75rem 1.1rem; margin-bottom:0.75rem; background:#EFF6FF; border-left:4px solid #0B1E3D;">
                <span style="font-size:0.82rem; font-weight:700; color:#1D4ED8; text-transform:uppercase;">Detected Paper Title</span><br/>
                <span style="font-size:1.02rem; font-weight:700; color:#0B1E3D;">{escape(str(view_data['paper_title']))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KPI & Export Header
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sections Populated", f"{avail_count} / 11" if sections else "Legacy Format")
    k2.metric("Missing / Unavailable", f"{11 - avail_count}" if sections else "-")
    k3.metric("Source Pages Cited", f"{len(cited_pages)} pages" if cited_pages else "N/A")
    k4.metric("Summary Length", str(view_data["summary_length"]))

    st.caption(f"Model: `{view_data['model_name']}` • Generated at: {view_data['created_at']}")

    qa_entries = list_qa_history_for_report(
        document_id=selected_doc["id"], filename=selected_doc["filename"], limit=20
    )
    stem = Path(selected_doc["filename"]).stem
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.0])
    with dl_col1:
        pdf_bytes = build_research_pdf_bytes(selected_doc, view_data, qa_entries)
        st.download_button(
            "⬇️ Download Summary PDF",
            data=pdf_bytes,
            file_name=f"ResearchMate_Summary_{stem}_{view_data['summary_length']}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with dl_col2:
        if deps.get("docx", True):
            docx_bytes = build_research_docx_bytes(selected_doc, view_data, qa_entries)
            st.download_button(
                "⬇️ Download Summary DOCX",
                data=docx_bytes,
                file_name=f"ResearchMate_Summary_{stem}_{view_data['summary_length']}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        else:
            st.info("Install `python-docx` to enable DOCX export.")

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    tab_struct, tab_overview, tab_history = st.tabs(
        ["📑 Structured Summary (11 Sections)", "📌 Executive Overview & Keywords", "🕒 Summary History"]
    )

    with tab_struct:
        if sections:
            for sec in sections:
                _render_structured_section_card(sec)
        else:
            st.info(
                "This document currently has a legacy summary saved. Click "
                "**Generate Summary & Keywords** above to generate the full 11-section structured analysis."
            )

    with tab_overview:
        col_short, col_detail = st.columns([1, 1.35], gap="large")
        with col_short:
            st.markdown(
                f"""
                <div class="rm-card">
                    <div class="rm-card-title">📌 Executive Summary ({escape(str(view_data['summary_length']))})</div>
                    <div style="color:#1E293B; line-height:1.65; font-size:0.95rem;">
                        {escape(view_data['short_summary'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_detail:
            paragraphs_html = "".join(
                f"<p style='margin-bottom:0.7rem;'>{escape(p.strip())}</p>"
                for p in view_data["detailed_summary"].split("\n\n")
                if p.strip()
            )
            st.markdown(
                f"""
                <div class="rm-card">
                    <div class="rm-card-title">📖 Detailed Multi-Section Synthesis</div>
                    <div style="color:#1E293B; line-height:1.65; font-size:0.94rem;">
                        {paragraphs_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="rm-card-title">🏷️ Important Keywords</div>', unsafe_allow_html=True)
        keywords = view_data.get("keywords", [])
        if keywords:
            render_keyword_pills(keywords)
            st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
            kw_df = pd.DataFrame(keywords).sort_values("score", ascending=True)
            fig = px.bar(
                kw_df,
                x="score",
                y="keyword",
                orientation="h",
                color="score",
                color_continuous_scale=["#93C5FD", "#1D4ED8", "#0B1E3D"],
                labels={"score": "Semantic Relevance", "keyword": "Keyword"},
            )
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=290,
                coloraxis_showscale=False,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                font=dict(color="#0F172A", size=12),
                xaxis=dict(color="#0F172A", tickfont=dict(color="#0F172A"), gridcolor="#E2E8F0"),
                yaxis=dict(color="#0F172A", tickfont=dict(color="#0F172A")),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No keywords were extracted for this document.")

    with tab_history:
        scope_choice = st.radio(
            "History Scope",
            options=["Selected Paper Only", "All Papers"],
            horizontal=True,
            key="sum_history_scope",
        )
        all_hist = list_summary_history(
            document_id=selected_doc["id"] if scope_choice == "Selected Paper Only" else None,
            limit=40,
        )
        if not all_hist:
            st.info("No structured summary history recorded yet.")
        else:
            for item in all_hist:
                secs = item.get("structured_sections") or []
                cov = sum(1 for s in secs if s.get("available"))
                hcol1, hcol2, hcol3 = st.columns([3.2, 0.8, 0.8], vertical_alignment="center")
                with hcol1:
                    st.markdown(
                        f"**{escape(item.get('filename', 'Paper'))}** — "
                        f"`{escape(str(item.get('summary_length', 'Medium')))}` "
                        f"({cov}/11 sections) • `{escape(str(item.get('created_at', '-')))}`"
                    )
                with hcol2:
                    if st.button("👁️ View", key=f"sum_hist_view_{item['id']}", width="stretch"):
                        st.session_state.selected_doc_id = item["document_id"]
                        st.session_state["active_summary_history_id"] = item["id"]
                        st.rerun()
                with hcol3:
                    if st.button("🗑️ Delete", key=f"sum_hist_del_{item['id']}", width="stretch"):
                        delete_summary_history_entry(item["id"])
                        if st.session_state.get("active_summary_history_id") == item["id"]:
                            st.session_state.pop("active_summary_history_id", None)
                        st.rerun()
