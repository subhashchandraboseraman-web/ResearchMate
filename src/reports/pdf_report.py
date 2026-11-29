"""Generate styled academic PDF research reports using ReportLab."""

from io import BytesIO
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_research_pdf_bytes(
    document: Dict[str, Any],
    summary_data: Optional[Dict[str, Any]],
    qa_entries: List[Dict[str, Any]],
) -> bytes:
    """Compile paper metadata, summaries, keywords, and Q&A history into PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"ResearchMate Report - {document.get('filename', 'Document')}",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B1E3D")
    blue = colors.HexColor("#1D4ED8")
    ice = colors.HexColor("#EFF6FF")
    border = colors.HexColor("#BFDBFE")

    title_style = ParagraphStyle(
        "RMTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=navy,
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "RMHeading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=blue,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "RMBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "RMMeta",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
    )

    story: List[Any] = []
    filename = escape(str(document.get("filename", "Unknown Document")))
    story.append(Paragraph("ResearchMate Academic Analysis Report", title_style))
    story.append(Paragraph(f"<b>Document:</b> {filename}", body_style))

    meta_rows = [
        ["Status", str(document.get("status", "-")), "Pages", str(document.get("page_count", 0))],
        ["Words", str(document.get("word_count", 0)), "Chunks", str(document.get("chunk_count", 0))],
        ["Uploaded", str(document.get("uploaded_at", "-")), "Processed", str(document.get("processed_at", "-") or "-")],
    ]
    table = Table(meta_rows, colWidths=[1.0 * inch, 2.2 * inch, 1.0 * inch, 2.2 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ice),
                ("TEXTCOLOR", (0, 0), (-1, -1), navy),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.6, border),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 10))

    if summary_data:
        paper_title = summary_data.get("paper_title")
        if paper_title:
            story.append(
                Paragraph(f"<b>Paper Title:</b> {escape(str(paper_title))}", body_style)
            )
        summary_len = summary_data.get("summary_length")
        if summary_len:
            story.append(
                Paragraph(
                    f"<i>Summary Length Mode: {escape(str(summary_len))} • "
                    f"Model: {escape(str(summary_data.get('model_name', '-')))}</i>",
                    meta_style,
                )
            )
        story.append(Paragraph("Short Summary", heading_style))
        for p_line in str(summary_data.get("short_summary", "")).split("\n\n"):
            if p_line.strip():
                story.append(Paragraph(escape(p_line.strip()), body_style))

        structured_sections = summary_data.get("structured_sections") or summary_data.get("sections") or []
        if structured_sections:
            story.append(Paragraph("Structured 11-Section Research Paper Breakdown", heading_style))
            for sec in structured_sections:
                sec_title = f"{sec.get('number', '')}. {sec.get('title', 'Section')}".strip(". ")
                pages = sec.get("source_pages") or []
                page_note = (
                    f"Source Pages: {', '.join(f'Page {p}' for p in pages)}"
                    if sec.get("available") and pages
                    else "Status: Not available / not explicitly covered in document"
                )
                story.append(Paragraph(f"<b>{escape(sec_title)}</b>", body_style))
                story.append(Paragraph(f"<i>{escape(page_note)}</i>", meta_style))
                for sec_para in str(sec.get("summary", "") or "").split("\n\n"):
                    if sec_para.strip():
                        story.append(Paragraph(escape(sec_para.strip()), body_style))
                story.append(Spacer(1, 3))
        else:
            story.append(Paragraph("Detailed Summary", heading_style))
            for para in str(summary_data.get("detailed_summary", "")).split("\n\n"):
                if para.strip():
                    story.append(Paragraph(escape(para.strip()), body_style))

        keywords = summary_data.get("keywords", [])
        if keywords:
            story.append(Paragraph("Important Keywords", heading_style))
            kw_text = ", ".join(escape(k["keyword"]) for k in keywords)
            story.append(Paragraph(kw_text, body_style))
    else:
        story.append(Paragraph("Summary", heading_style))
        story.append(
            Paragraph("No AI summary has been generated for this document yet.", meta_style)
        )

    story.append(Paragraph("Question & Answer History", heading_style))
    if qa_entries:
        for idx, item in enumerate(qa_entries, start=1):
            q_text = escape(str(item.get("question", "")))
            a_text = escape(str(item.get("answer", "")))
            story.append(Paragraph(f"<b>Q{idx}:</b> {q_text}", body_style))
            story.append(Paragraph(f"<b>Answer:</b> {a_text}", body_style))
            sources = item.get("sources") or []
            if sources:
                pages = ", ".join(
                    f"{escape(str(s.get('filename', '')))} (Page {s.get('page_number', '?')})"
                    for s in sources
                )
                story.append(Paragraph(f"<i>Sources: {pages}</i>", meta_style))
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No Q&A records recorded for this document yet.", meta_style))

    doc.build(story)
    return buffer.getvalue()


def build_comparison_pdf_bytes(comparison_result: Dict[str, Any]) -> bytes:
    """Compile a 2-5 paper comparison matrix, similarities, differences, and research gaps into PDF bytes."""
    buffer = BytesIO()
    papers = comparison_result.get("papers") or []
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="ResearchMate Multi-Paper Comparison Report",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B1E3D")
    blue = colors.HexColor("#1D4ED8")
    ice = colors.HexColor("#EFF6FF")
    border = colors.HexColor("#BFDBFE")

    title_style = ParagraphStyle("RMCompTitle", parent=styles["Heading1"], fontSize=17, leading=21, textColor=navy, spaceAfter=4)
    heading_style = ParagraphStyle("RMCompHead", parent=styles["Heading2"], fontSize=12.5, leading=16, textColor=blue, spaceBefore=10, spaceAfter=5)
    cell_style = ParagraphStyle("RMCompCell", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1E293B"))
    cell_head_style = ParagraphStyle("RMCompCellHead", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=navy)
    body_style = ParagraphStyle("RMCompBody", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1E293B"), spaceAfter=4)
    meta_style = ParagraphStyle("RMCompMeta", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor("#475569"), spaceAfter=4)

    story: List[Any] = [
        Paragraph("ResearchMate Multi-Paper Research Comparison Report", title_style),
        Paragraph(
            f"Compared Papers: {len(papers)} &nbsp;•&nbsp; Grounded Cells: "
            f"{comparison_result.get('grounded_cells', 0)}/{comparison_result.get('total_cells', 0)} &nbsp;•&nbsp; "
            f"Model: {escape(str(comparison_result.get('model_name', '-')))}",
            meta_style,
        ),
        Spacer(1, 6),
    ]

    # Overview table of selected PDFs
    story.append(Paragraph("1. Selected Research Papers", heading_style))
    ov_data = [[
        Paragraph("<b>PDF Filename</b>", cell_head_style),
        Paragraph("<b>Detected Title</b>", cell_head_style),
        Paragraph("<b>Pages</b>", cell_head_style),
        Paragraph("<b>Chunks</b>", cell_head_style),
    ]]
    for p in papers:
        ov_data.append([
            Paragraph(escape(str(p.get("filename", ""))), cell_head_style),
            Paragraph(escape(str(p.get("paper_title", ""))), cell_style),
            Paragraph(str(p.get("page_count", 0)), cell_style),
            Paragraph(str(p.get("chunk_count", 0)), cell_style),
        ])
    ov_table = Table(ov_data, colWidths=[2.2 * inch, 6.4 * inch, 0.9 * inch, 0.9 * inch], repeatRows=1)
    ov_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ice),
        ("GRID", (0, 0), (-1, -1), 0.5, border),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ov_table)
    story.append(Spacer(1, 8))

    # Structured 9-dimension comparison matrix table
    story.append(Paragraph("2. Structured 9-Dimension Comparison Matrix", heading_style))
    matrix_rows = comparison_result.get("comparison_matrix") or []
    if papers and matrix_rows:
        dim_col_w = 1.45 * inch
        paper_col_w = (10.5 * inch - dim_col_w) / len(papers)
        header_row = [Paragraph("<b>Dimension</b>", cell_head_style)] + [
            Paragraph(f"<b>{escape(str(p.get('filename', '')))}</b>", cell_head_style)
            for p in papers
        ]
        mat_data = [header_row]
        for row in matrix_rows:
            r_cells = [Paragraph(f"<b>{escape(str(row.get('dimension', '')))}</b>", cell_head_style)]
            for cell in row.get("cells") or []:
                if cell.get("available"):
                    snippet = str(cell.get("summary", "")).replace("\n\n", " ").strip()
                    if len(snippet) > 340:
                        snippet = snippet[:337].rstrip() + "..."
                    cite = escape(str(cell.get("citation", "")))
                    txt_html = f"{escape(snippet)}<br/><i>Source: {cite}</i>"
                else:
                    txt_html = f"<i>{escape(str(cell.get('summary', 'Not reported in the uploaded paper')))}</i>"
                r_cells.append(Paragraph(txt_html, cell_style))
            mat_data.append(r_cells)

        mat_table = Table(mat_data, colWidths=[dim_col_w] + [paper_col_w] * len(papers), repeatRows=1)
        mat_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ice),
            ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#F8FAFC")),
            ("GRID", (0, 0), (-1, -1), 0.5, border),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(mat_table)
        story.append(Spacer(1, 8))

    def _append_insight_section(sec_title: str, items: List[Dict[str, Any]], label_key: str, text_key: str) -> None:
        story.append(Paragraph(sec_title, heading_style))
        if not items:
            story.append(Paragraph("No items reported.", meta_style))
            return
        for item in items:
            lbl = escape(str(item.get(label_key, "Finding")))
            desc = escape(str(item.get(text_key, "")))
            cites = escape(str(item.get("citations", "-")))
            story.append(Paragraph(f"<b>{lbl}:</b> {desc}", body_style))
            story.append(Paragraph(f"<i>Citations: {cites}</i>", meta_style))

    _append_insight_section("3. Key Similarities Across Papers", comparison_result.get("similarities") or [], "aspect", "finding")
    _append_insight_section("4. Key Differences Across Papers", comparison_result.get("differences") or [], "aspect", "finding")
    _append_insight_section("5. Evidence-Backed Research Gaps", comparison_result.get("research_gaps") or [], "gap_type", "description")

    doc.build(story)
    return buffer.getvalue()
