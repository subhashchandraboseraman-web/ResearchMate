"""Paper Comparison page: Multi-paper comparison matrix, gaps, Plotly charts, and PDF/DOCX export."""

from html import escape
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database.repositories import (
    delete_comparison_history_entry,
    get_all_settings,
    get_chunks_for_document,
    get_latest_structured_summary,
    list_comparison_history,
    list_documents,
    save_comparison_history,
)
from src.nlp.engine_status import check_dependencies
from src.nlp.paper_comparator import NOT_REPORTED_TEXT, compare_research_papers
from src.reports.docx_report import build_comparison_docx_bytes
from src.reports.pdf_report import build_comparison_pdf_bytes
from src.ui.components import (
    render_dependency_warning,
    render_empty_state,
    render_page_header,
)
from src.ui.theme import navigate_to


def _render_insight_cards(
    items: List[Dict[str, Any]],
    title_key: str,
    body_key: str,
    border_color: str,
) -> None:
    """Render evidence-backed similarity, difference, or research-gap cards."""
    if not items:
        st.info("No items identified for the selected papers.")
        return
    for item in items:
        heading = escape(str(item.get(title_key, "Finding")))
        body = escape(str(item.get(body_key, "")))
        cites = escape(str(item.get("citations", "-")))
        st.markdown(
            f"""
            <div class="rm-card" style="border-left: 4px solid {border_color}; padding: 0.9rem 1.15rem; margin-bottom: 0.65rem;">
                <div style="font-weight:700; color:#0B1E3D; font-size:0.98rem; margin-bottom:0.35rem;">
                    {heading}
                </div>
                <div style="color:#1E293B; line-height:1.62; font-size:0.92rem; margin-bottom:0.35rem;">
                    {body}
                </div>
                <div style="color:#475569; font-size:0.82rem; font-style:italic;">
                    📌 Sources: {cites}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_comparison_page() -> None:
    """Render the Stage 4 Multi-Paper Research Comparison workspace."""
    render_page_header(
        "Paper Comparison",
        "Compare 2 to 5 processed research papers across 9 structured dimensions, research gaps, and visual analytics.",
        icon="⚖️",
    )

    processed_docs = list_documents(status_filter="Processed")
    if len(processed_docs) < 2:
        render_empty_state(
            "At Least 2 Processed Papers Needed",
            f"Currently {len(processed_docs)} processed paper(s) are available. Upload and process at least 2 PDFs to compare them side by side.",
            icon="⚖️",
        )
        if st.button("📄 Upload Research Paper", type="primary"):
            navigate_to("Upload Research Paper")
        return

    doc_map = {f"{d['filename']} ({d['page_count']} pages)": d for d in processed_docs}
    labels = list(doc_map.keys())
    default_labels = labels[: min(3, len(labels))]

    sel_col, opt_col, btn_col = st.columns([2.2, 1.3, 1.2], vertical_alignment="bottom")
    with sel_col:
        selected_labels = st.multiselect(
            "Select 2 to 5 Processed Research Papers",
            options=labels,
            default=default_labels,
            max_selections=5,
            help="Choose between 2 and 5 processed PDFs from your workspace.",
            key="cmp_selected_papers",
        )
    with opt_col:
        reuse_cached = st.checkbox(
            "Reuse saved summaries",
            value=True,
            help="Reuses cached 11-section structured extractions when available for faster comparison.",
            key="cmp_reuse_cached",
        )

    deps = check_dependencies()
    missing = [
        pkg
        for pkg in ("transformers", "sentence_transformers", "torch")
        if not deps.get(pkg, False)
    ]

    valid_count = 2 <= len(selected_labels) <= 5
    with btn_col:
        compare_clicked = st.button(
            "⚖️ Compare Papers",
            type="primary",
            width="stretch",
            disabled=bool(missing) or not valid_count,
        )

    if missing:
        render_dependency_warning(missing, "Multi-Paper Research Comparison")
    elif not valid_count:
        st.info("Please select between **2 and 5** processed papers above to run comparison.")

    if compare_clicked and valid_count and not missing:
        settings = get_all_settings()
        sum_model = settings.get("summarization_model", "sshleifer/distilbart-cnn-6-6")
        emb_model = settings.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

        papers_payload = []
        for lbl in selected_labels:
            doc = doc_map[lbl]
            chunks = get_chunks_for_document(doc["id"])
            cached = get_latest_structured_summary(doc["id"]) if reuse_cached else None
            papers_payload.append(
                {
                    "document": doc,
                    "chunks": chunks,
                    "cached_structured": cached,
                }
            )

        with st.spinner(f"Comparing {len(papers_payload)} papers across 9 structured dimensions..."):
            try:
                comp_res = compare_research_papers(
                    papers=papers_payload,
                    model_name=sum_model,
                    embedding_model=emb_model,
                    summary_length="Medium",
                )
                save_comparison_history(comp_res)
                st.session_state["last_comparison_result"] = comp_res
                st.success(
                    f"Comparison completed and saved across {comp_res['paper_count']} papers "
                    f"({comp_res['grounded_cells']}/{comp_res['total_cells']} matrix cells grounded)."
                )
            except Exception as exc:
                st.error(f"Paper comparison failed: {exc}")

    comp_res = st.session_state.get("last_comparison_result")
    saved_history = list_comparison_history(limit=25)
    if comp_res is None and saved_history and saved_history[0].get("result"):
        comp_res = saved_history[0]["result"]
        st.session_state["last_comparison_result"] = comp_res

    if not comp_res:
        render_empty_state(
            "Ready to Compare Papers",
            "Select 2 to 5 papers above and click 'Compare Papers' to generate the comparison matrix, research gaps, charts, and downloadable PDF/DOCX reports.",
            icon="📊",
        )
        return

    # KPI Summary Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Papers Compared", comp_res["paper_count"])
    k2.metric("Grounded Matrix Cells", f"{comp_res['grounded_cells']} / {comp_res['total_cells']}")
    k3.metric("Not Reported Cells", comp_res["unavailable_cells"])
    k4.metric("Research Gaps Found", len(comp_res.get("research_gaps") or []))

    # Download Controls (PDF & DOCX)
    dl1, dl2, _ = st.columns([1.3, 1.3, 2.0])
    with dl1:
        pdf_bytes = build_comparison_pdf_bytes(comp_res)
        st.download_button(
            "⬇️ Download Comparison PDF",
            data=pdf_bytes,
            file_name=f"ResearchMate_Comparison_{comp_res['paper_count']}papers.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with dl2:
        if deps.get("docx", True):
            docx_bytes = build_comparison_docx_bytes(comp_res)
            st.download_button(
                "⬇️ Download Comparison DOCX",
                data=docx_bytes,
                file_name=f"ResearchMate_Comparison_{comp_res['paper_count']}papers.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        else:
            st.info("Install `python-docx` to enable DOCX export.")

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    tab_matrix, tab_insights, tab_charts, tab_comp_hist = st.tabs(
        [
            "📊 Comparison Matrix",
            "🔍 Similarities, Differences & Research Gaps",
            "📈 Visual Analytics",
            "🕒 Comparison History",
        ]
    )

    papers_meta = comp_res["papers"]
    matrix_rows = comp_res["comparison_matrix"]

    with tab_matrix:
        # Clean overview comparison dataframe
        table_records: List[Dict[str, str]] = []
        for row in matrix_rows:
            rec: Dict[str, str] = {"Dimension": row["dimension"]}
            for p_meta, cell in zip(papers_meta, row["cells"]):
                fn = p_meta["filename"]
                if cell["available"]:
                    snippet = cell["summary"].replace("\n\n", " ").strip()
                    if len(snippet) > 220:
                        snippet = snippet[:217].rstrip() + "..."
                    rec[fn] = f"{snippet} [{cell['citation']}]"
                else:
                    rec[fn] = NOT_REPORTED_TEXT
            table_records.append(rec)

        st.dataframe(pd.DataFrame(table_records), width="stretch", hide_index=True)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="rm-card-title">Evidence-Backed Dimension Details &amp; Source Excerpts</div>', unsafe_allow_html=True)

        for row in matrix_rows:
            with st.expander(f"📌 {row['dimension']}", expanded=False):
                for p_meta, cell in zip(papers_meta, row["cells"]):
                    fn = escape(p_meta["filename"])
                    if cell["available"]:
                        cite_badge = (
                            f'<span style="background:#DCFCE7; color:#166534; padding:0.15rem 0.55rem; '
                            f'border-radius:999px; font-size:0.78rem; font-weight:700;">'
                            f'📌 {escape(cell["citation"])}</span>'
                        )
                        body_html = "".join(
                            f"<p style='margin:0 0 0.45rem 0;'>{escape(p.strip())}</p>"
                            for p in cell["summary"].split("\n\n")
                            if p.strip()
                        )
                        border_col = "#1D4ED8"
                    else:
                        cite_badge = (
                            '<span style="background:#F1F5F9; color:#475569; padding:0.15rem 0.55rem; '
                            'border-radius:999px; font-size:0.78rem; font-weight:700;">'
                            'Not Reported</span>'
                        )
                        body_html = f"<p style='margin:0; color:#64748B;'>{escape(NOT_REPORTED_TEXT)}</p>"
                        border_col = "#CBD5E1"

                    st.markdown(
                        f"""
                        <div class="rm-card" style="border-left:4px solid {border_col}; padding:0.85rem 1.05rem; margin-bottom:0.55rem;">
                            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.35rem;">
                                <strong style="color:#0B1E3D;">📄 {fn}</strong>
                                {cite_badge}
                            </div>
                            <div style="color:#1E293B; font-size:0.91rem; line-height:1.6;">
                                {body_html}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if cell["available"] and cell.get("evidence"):
                        for ev in cell["evidence"]:
                            st.caption(f"Excerpt ({p_meta['filename']} — Page {ev['page_number']}): {ev['text']}")

    with tab_insights:
        c_sim, c_diff = st.columns(2, gap="large")
        with c_sim:
            st.markdown('<div class="rm-card-title">🤝 Similarities Across Papers</div>', unsafe_allow_html=True)
            _render_insight_cards(comp_res.get("similarities") or [], "aspect", "finding", "#16A34A")
        with c_diff:
            st.markdown('<div class="rm-card-title">🔀 Key Differences Across Papers</div>', unsafe_allow_html=True)
            _render_insight_cards(comp_res.get("differences") or [], "aspect", "finding", "#1D4ED8")

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="rm-card-title">🧩 Evidence-Backed Research Gaps</div>', unsafe_allow_html=True)
        _render_insight_cards(comp_res.get("research_gaps") or [], "gap_type", "description", "#D97706")

    with tab_charts:
        short_names = [
            p["filename"][:22] + ("..." if len(p["filename"]) > 22 else "")
            for p in papers_meta
        ]
        # Make short chart labels unique if two truncated stems collide
        seen_lbls: Dict[str, int] = {}
        unique_names: List[str] = []
        for nm in short_names:
            cnt = seen_lbls.get(nm, 0) + 1
            seen_lbls[nm] = cnt
            unique_names.append(nm if cnt == 1 else f"{nm} ({cnt})")

        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            st.markdown('<div class="rm-card-title">Cross-Paper Semantic Similarity Heatmap</div>', unsafe_allow_html=True)
            sim_df = pd.DataFrame(
                comp_res["pairwise_similarity"],
                index=unique_names,
                columns=unique_names,
            )
            fig_sim = px.imshow(
                sim_df,
                text_auto=".2f",
                zmin=0.0,
                zmax=1.0,
                color_continuous_scale=["#EFF6FF", "#60A5FA", "#0B1E3D"],
                labels=dict(color="Cosine Sim"),
            )
            fig_sim.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                height=340,
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A", size=11),
            )
            st.plotly_chart(fig_sim, width="stretch")

        with ch2:
            st.markdown('<div class="rm-card-title">Reported Dimensions vs. Page Scope</div>', unsafe_allow_html=True)
            scope_rows = []
            for nm, prof in zip(unique_names, papers_meta):
                reported_cnt = sum(1 for cell in prof["dimensions"].values() if cell["available"])
                scope_rows.append(
                    {
                        "Paper": nm,
                        "Grounded Dimensions (out of 9)": reported_cnt,
                        "PDF Pages": prof["page_count"],
                    }
                )
            fig_bar = px.bar(
                pd.DataFrame(scope_rows),
                x="Paper",
                y=["Grounded Dimensions (out of 9)", "PDF Pages"],
                barmode="group",
                color_discrete_sequence=["#1D4ED8", "#0B1E3D"],
            )
            fig_bar.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                height=340,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                font=dict(color="#0F172A", size=11),
            )
            st.plotly_chart(fig_bar, width="stretch")

        st.markdown('<div class="rm-card-title">Dimension Evidence Coverage Heatmap (Source Pages Cited per Cell)</div>', unsafe_allow_html=True)
        cov_matrix = [
            [len(cell["source_pages"]) if cell["available"] else 0 for cell in row["cells"]]
            for row in matrix_rows
        ]
        cov_df = pd.DataFrame(
            cov_matrix,
            index=[r["dimension"] for r in matrix_rows],
            columns=unique_names,
        )
        fig_cov = px.imshow(
            cov_df,
            text_auto=True,
            color_continuous_scale=["#F1F5F9", "#93C5FD", "#1D4ED8", "#0B1E3D"],
            labels=dict(color="Pages Cited"),
        )
        fig_cov.update_layout(
            margin=dict(l=10, r=10, t=20, b=10),
            height=380,
            paper_bgcolor="#FFFFFF",
            font=dict(color="#0F172A", size=11),
        )
        st.plotly_chart(fig_cov, width="stretch")

    with tab_comp_hist:
        if not saved_history:
            st.info("No saved paper comparisons yet. Click 'Compare Papers' above to record history.")
        else:
            for item in saved_history:
                files_lbl = ", ".join(item.get("filenames") or [])
                h1, h2, h3 = st.columns([3.2, 0.8, 0.8], vertical_alignment="center")
                with h1:
                    st.markdown(
                        f"**{int(item.get('paper_count', 0))} Papers:** {escape(files_lbl)} "
                        f"• `{escape(str(item.get('created_at', '-')))}`"
                    )
                with h2:
                    if st.button("👁️ Load", key=f"cmp_hist_load_{item['id']}", width="stretch"):
                        st.session_state["last_comparison_result"] = item.get("result")
                        st.rerun()
                with h3:
                    if st.button("🗑️ Delete", key=f"cmp_hist_del_{item['id']}", width="stretch"):
                        delete_comparison_history_entry(item["id"])
                        if st.session_state.get("last_comparison_result") == item.get("result"):
                            st.session_state.pop("last_comparison_result", None)
                        st.rerun()
