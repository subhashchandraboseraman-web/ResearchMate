"""Generate styled Microsoft Word (.docx) research paper summary reports."""

from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence

from docx import Document
from docx.shared import Inches, Pt, RGBColor


def _set_cell_text(cell, text: str, bold: bool = False, color: Optional[RGBColor] = None) -> None:
    para = cell.paragraphs[0]
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(2)
    run = para.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(9.5)
    if color is not None:
        run.font.color.rgb = color


def build_research_docx_bytes(
    document: Dict[str, Any],
    summary_data: Optional[Dict[str, Any]],
    qa_entries: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Compile paper metadata, structured 11-section summary, keywords, and Q&A into DOCX bytes."""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    navy = RGBColor(0x0B, 0x1E, 0x3D)
    blue = RGBColor(0x1D, 0x4E, 0xD8)
    slate = RGBColor(0x47, 0x55, 0x69)
    dark_text = RGBColor(0x1E, 0x29, 0x3B)

    title_p = doc.add_paragraph()
    title_run = title_p.add_run("ResearchMate Academic Analysis Report")
    title_run.bold = True
    title_run.font.size = Pt(18)
    title_run.font.color.rgb = navy

    sub_p = doc.add_paragraph()
    sub_run = sub_p.add_run(f"Document: {document.get('filename', 'Unknown Document')}")
    sub_run.bold = True
    sub_run.font.size = Pt(11)
    sub_run.font.color.rgb = dark_text

    # Metadata summary table
    sum_len = (summary_data or {}).get("summary_length") or "Standard"
    model_name = (summary_data or {}).get("model_name") or "-"
    meta_rows = [
        ("Status", str(document.get("status", "-")), "Pages", str(document.get("page_count", 0))),
        ("Words", str(document.get("word_count", 0)), "Chunks", str(document.get("chunk_count", 0))),
        ("Summary Length", str(sum_len), "Model", str(model_name)),
        ("Uploaded", str(document.get("uploaded_at", "-")), "Processed", str(document.get("processed_at", "-") or "-")),
    ]
    table = doc.add_table(rows=len(meta_rows), cols=4)
    table.style = "Table Grid"
    for r_idx, row_vals in enumerate(meta_rows):
        row_cells = table.rows[r_idx].cells
        _set_cell_text(row_cells[0], row_vals[0], bold=True, color=navy)
        _set_cell_text(row_cells[1], row_vals[1], bold=False, color=dark_text)
        _set_cell_text(row_cells[2], row_vals[2], bold=True, color=navy)
        _set_cell_text(row_cells[3], row_vals[3], bold=False, color=dark_text)

    def _add_heading(text: str) -> None:
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(4)
        hr = h.add_run(text)
        hr.bold = True
        hr.font.size = Pt(13)
        hr.font.color.rgb = blue

    if summary_data:
        paper_title = summary_data.get("paper_title")
        if paper_title:
            tp = doc.add_paragraph()
            tr1 = tp.add_run("Paper Title: ")
            tr1.bold = True
            tr1.font.size = Pt(10.5)
            tr1.font.color.rgb = navy
            tr2 = tp.add_run(str(paper_title))
            tr2.font.size = Pt(10.5)
            tr2.font.color.rgb = dark_text

        _add_heading("Executive Summary")
        for exec_para in str(summary_data.get("short_summary", "") or "").split("\n\n"):
            if exec_para.strip():
                exec_p = doc.add_paragraph()
                exec_p.paragraph_format.space_after = Pt(4)
                exec_r = exec_p.add_run(exec_para.strip())
                exec_r.font.size = Pt(10.5)
                exec_r.font.color.rgb = dark_text

        structured_sections = summary_data.get("structured_sections") or summary_data.get("sections") or []
        if structured_sections:
            _add_heading("Structured Research Paper Breakdown (11 Sections)")
            for sec in structured_sections:
                sec_title = f"{sec.get('number', '')}. {sec.get('title', 'Section')}".strip(". ")
                sec_h = doc.add_paragraph()
                sec_h.paragraph_format.space_before = Pt(8)
                sec_h.paragraph_format.space_after = Pt(2)
                shr = sec_h.add_run(sec_title)
                shr.bold = True
                shr.font.size = Pt(11)
                shr.font.color.rgb = navy

                pages = sec.get("source_pages") or []
                meta_line = (
                    f"Source Pages: {', '.join(f'Page {p}' for p in pages)}"
                    if sec.get("available") and pages
                    else "Status: Information not available in the uploaded document"
                )
                mp = doc.add_paragraph()
                mp.paragraph_format.space_before = Pt(0)
                mp.paragraph_format.space_after = Pt(2)
                mr = mp.add_run(meta_line)
                mr.italic = True
                mr.font.size = Pt(9)
                mr.font.color.rgb = slate

                sec_blocks = [
                    blk.strip()
                    for blk in str(sec.get("summary", "") or "").split("\n\n")
                    if blk.strip()
                ] or [str(sec.get("summary", "") or "")]
                for blk in sec_blocks:
                    bp = doc.add_paragraph()
                    bp.paragraph_format.space_after = Pt(4)
                    br = bp.add_run(blk)
                    br.font.size = Pt(10)
                    br.font.color.rgb = dark_text
        else:
            _add_heading("Detailed Summary")
            for para in str(summary_data.get("detailed_summary", "")).split("\n\n"):
                if para.strip():
                    dp = doc.add_paragraph(para.strip())
                    dp.runs[0].font.size = Pt(10)
                    dp.runs[0].font.color.rgb = dark_text

        keywords = summary_data.get("keywords") or []
        if keywords:
            _add_heading("Important Technical Keywords")
            kw_line = ", ".join(
                f"{k['keyword']} ({k['score']:.2f})" if isinstance(k, dict) else str(k)
                for k in keywords
            )
            kp = doc.add_paragraph(kw_line)
            kp.runs[0].font.size = Pt(10)
            kp.runs[0].font.color.rgb = dark_text
    else:
        _add_heading("Summary")
        doc.add_paragraph("No AI summary has been generated for this document yet.")

    if qa_entries:
        _add_heading("Question & Answer History")
        for idx, item in enumerate(qa_entries, start=1):
            qp = doc.add_paragraph()
            q_label = qp.add_run(f"Q{idx}: ")
            q_label.bold = True
            q_label.font.size = Pt(10)
            qp.add_run(str(item.get("question", ""))).font.size = Pt(10)

            ap = doc.add_paragraph()
            a_label = ap.add_run("Answer: ")
            a_label.bold = True
            a_label.font.size = Pt(10)
            ap.add_run(str(item.get("answer", ""))).font.size = Pt(10)

            sources = item.get("sources") or []
            if sources:
                pages = ", ".join(
                    f"{s.get('filename', '')} (Page {s.get('page_number', '?')})"
                    for s in sources
                )
                sp = doc.add_paragraph()
                sr = sp.add_run(f"Sources: {pages}")
                sr.italic = True
                sr.font.size = Pt(9)
                sr.font.color.rgb = slate

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def build_comparison_docx_bytes(comparison_result: Dict[str, Any]) -> bytes:
    """Compile a 2-5 paper comparison matrix, similarities, differences, and research gaps into DOCX bytes."""
    from docx.enum.section import WD_ORIENT

    doc = Document()
    papers = comparison_result.get("papers") or []
    for section in doc.sections:
        if len(papers) >= 3:
            section.orientation = WD_ORIENT.LANDSCAPE
            section.page_width, section.page_height = section.page_height, section.page_width
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    navy = RGBColor(0x0B, 0x1E, 0x3D)
    blue = RGBColor(0x1D, 0x4E, 0xD8)
    slate = RGBColor(0x47, 0x55, 0x69)
    dark_text = RGBColor(0x1E, 0x29, 0x3B)

    tp = doc.add_paragraph()
    tr = tp.add_run("ResearchMate Multi-Paper Research Comparison Report")
    tr.bold = True
    tr.font.size = Pt(17)
    tr.font.color.rgb = navy

    sub = doc.add_paragraph()
    sr = sub.add_run(
        f"Compared Papers: {len(papers)} • Grounded Cells: "
        f"{comparison_result.get('grounded_cells', 0)}/{comparison_result.get('total_cells', 0)} • "
        f"Model: {comparison_result.get('model_name', '-')}"
    )
    sr.font.size = Pt(9.5)
    sr.font.color.rgb = slate

    def _add_h(text: str) -> None:
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(11)
        h.paragraph_format.space_after = Pt(4)
        hr = h.add_run(text)
        hr.bold = True
        hr.font.size = Pt(12.5)
        hr.font.color.rgb = blue

    _add_h("1. Selected Research Papers")
    ov_table = doc.add_table(rows=len(papers) + 1, cols=4)
    ov_table.style = "Table Grid"
    for c_idx, h_lbl in enumerate(("PDF Filename", "Detected Title", "Pages", "Chunks")):
        _set_cell_text(ov_table.rows[0].cells[c_idx], h_lbl, bold=True, color=navy)
    for r_idx, p in enumerate(papers, start=1):
        _set_cell_text(ov_table.rows[r_idx].cells[0], str(p.get("filename", "")), bold=True, color=dark_text)
        _set_cell_text(ov_table.rows[r_idx].cells[1], str(p.get("paper_title", "")), color=dark_text)
        _set_cell_text(ov_table.rows[r_idx].cells[2], str(p.get("page_count", 0)), color=dark_text)
        _set_cell_text(ov_table.rows[r_idx].cells[3], str(p.get("chunk_count", 0)), color=dark_text)

    _add_h("2. Structured Comparison Matrix")
    matrix_rows = comparison_result.get("comparison_matrix") or []
    mat_table = doc.add_table(rows=len(matrix_rows) + 1, cols=len(papers) + 1)
    mat_table.style = "Table Grid"
    _set_cell_text(mat_table.rows[0].cells[0], "Dimension", bold=True, color=navy)
    for c_idx, p in enumerate(papers, start=1):
        _set_cell_text(mat_table.rows[0].cells[c_idx], str(p.get("filename", "")), bold=True, color=navy)

    for r_idx, row in enumerate(matrix_rows, start=1):
        _set_cell_text(mat_table.rows[r_idx].cells[0], str(row.get("dimension", "")), bold=True, color=navy)
        for c_idx, cell in enumerate(row.get("cells") or [], start=1):
            if cell.get("available"):
                txt = f"{cell.get('summary', '').strip()}\n[Source: {cell.get('citation', '')}]"
            else:
                txt = str(cell.get("summary", "Not reported in the uploaded paper"))
            _set_cell_text(mat_table.rows[r_idx].cells[c_idx], txt, color=dark_text if cell.get("available") else slate)

    def _add_insight_block(heading: str, items: Sequence[Dict[str, Any]], label_key: str, text_key: str) -> None:
        _add_h(heading)
        if not items:
            doc.add_paragraph("No items reported.")
            return
        for item in items:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            r1 = p.add_run(f"{item.get(label_key, 'Finding')}: ")
            r1.bold = True
            r1.font.size = Pt(10)
            r1.font.color.rgb = navy
            r2 = p.add_run(str(item.get(text_key, "")))
            r2.font.size = Pt(10)
            r2.font.color.rgb = dark_text
            cp = doc.add_paragraph()
            cp.paragraph_format.space_after = Pt(5)
            cr = cp.add_run(f"Citations: {item.get('citations', '-')}")
            cr.italic = True
            cr.font.size = Pt(9)
            cr.font.color.rgb = slate

    _add_insight_block("3. Key Similarities Across Papers", comparison_result.get("similarities") or [], "aspect", "finding")
    _add_insight_block("4. Key Differences Across Papers", comparison_result.get("differences") or [], "aspect", "finding")
    _add_insight_block("5. Evidence-Backed Research Gaps", comparison_result.get("research_gaps") or [], "gap_type", "description")

    out = BytesIO()
    doc.save(out)
    return out.getvalue()
