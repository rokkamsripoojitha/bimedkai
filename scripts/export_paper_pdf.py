"""Export reports/research_paper.md to a publication-formatted PDF (reports/research_paper.pdf)."""

import os
import re
import sys
import html
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    Preformatted,
    HRFlowable,
)


def _clean_inline_markdown(text: str) -> str:
    """Convert inline markdown formatting to safe ReportLab XML markup."""
    # Replace common Unicode / LaTeX math sequences cleanly for standard PDF fonts
    replacements = {
        "$d \\in \\{1, 2, 3\\}$": "d in {1, 2, 3}",
        "d \\in \\{1, 2, 3\\}": "d in {1, 2, 3}",
        "$\\ge$": ">=",
        "\\ge": ">=",
        "$\\le$": "<=",
        "\\le": "<=",
        "$\\times$": "x",
        "\\times": "x",
        "$\\rightarrow$": "->",
        "\\rightarrow": "->",
        "\\Delta": "Delta",
        "\\alpha": "alpha",
        "\\pm": "+/-",
        "±": "+/-",
        "≥": ">=",
        "≤": "<=",
        "→": "->",
        "×": "x",
        "—": "--",
        "–": "-",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)

    # Strip remaining single-$ inline math wrappers cleanly
    text = re.sub(r"\$([^\$]+)\$", r"\1", text)
    # Convert markdown links [label](url) to label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    escaped = html.escape(text, quote=False)
    # Bold **...**
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    # Italic *...*
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", escaped)
    # Inline code `...`
    escaped = re.sub(r"`([^`]+?)`", r"<font name='Courier' size='9'>\1</font>", escaped)
    return escaped


def _parse_markdown_table(table_lines: List[str], body_style: ParagraphStyle) -> Table:
    """Parse markdown pipe-delimited lines into a styled ReportLab Table."""
    rows = []
    for i, raw in enumerate(table_lines):
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        if i == 1 and all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells):
            continue
        rows.append(cells)

    if not rows:
        return None

    col_count = max(len(r) for r in rows)
    usable_width = 6.7 * inch
    col_widths = [usable_width / col_count] * col_count

    header_style = ParagraphStyle(
        "TblHeader", parent=body_style, fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white
    )
    cell_style = ParagraphStyle(
        "TblCell", parent=body_style, fontName="Helvetica", fontSize=8, leading=10
    )

    formatted_rows = []
    for r_idx, row in enumerate(rows):
        padded = row + [""] * (col_count - len(row))
        st = header_style if r_idx == 0 else cell_style
        formatted_rows.append([Paragraph(_clean_inline_markdown(c), st) for c in padded])

    tbl = Table(formatted_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(7.6 * inch, 0.55 * inch, f"BiomedKAI Research Paper | Page {doc.page}")
    canvas.restoreState()


def export_markdown_to_pdf(
    md_path: str = "reports/research_paper.md",
    pdf_path: str = "reports/research_paper.pdf",
) -> str:
    """Render Markdown paper (with tables and genuine figures) into a multi-page PDF."""
    if not os.path.exists(md_path):
        raise FileNotFoundError(f"Markdown source not found: {md_path}")

    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=LETTER,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title="Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=10, textColor=colors.HexColor("#122b40")
    )
    h2_style = ParagraphStyle(
        "PaperH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f4e78")
    )
    h3_style = ParagraphStyle(
        "PaperH3", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2c3e50")
    )
    body_style = ParagraphStyle(
        "PaperBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.8, leading=13.5, spaceAfter=5
    )
    bullet_style = ParagraphStyle(
        "PaperBullet", parent=body_style, leftIndent=16, bulletIndent=6, spaceAfter=3
    )
    quote_style = ParagraphStyle(
        "PaperQuote", parent=body_style, leftIndent=14, rightIndent=10, fontName="Helvetica-Oblique", backColor=colors.HexColor("#f4f6f9"), borderPadding=6
    )
    code_style = ParagraphStyle(
        "PaperCode", parent=styles["Code"], fontName="Courier", fontSize=8, leading=10, backColor=colors.HexColor("#f5f5f5")
    )

    story = []
    i = 0
    in_code = False
    code_buf: List[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                story.append(Preformatted("\n".join(code_buf), code_style))
                story.append(Spacer(1, 6))
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not stripped:
            story.append(Spacer(1, 3))
            i += 1
            continue

        if stripped == "---":
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cccccc"), spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # Image embed: ![alt](relative_or_abs_path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            alt_text, rel_path = img_match.group(1), img_match.group(2)
            candidate_path = rel_path
            if not os.path.isabs(candidate_path):
                candidate_path = os.path.normpath(os.path.join(os.path.dirname(md_path), rel_path))
                if not os.path.exists(candidate_path):
                    candidate_path = os.path.normpath(rel_path)
            if os.path.exists(candidate_path) and candidate_path.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image(candidate_path, width=6.2 * inch, height=3.8 * inch, kind="proportional")
                story.append(Spacer(1, 4))
                story.append(img)
                if alt_text:
                    story.append(Paragraph(f"<i>{_clean_inline_markdown(alt_text)}</i>", body_style))
                story.append(Spacer(1, 6))
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and "|" in stripped[1:]:
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            tbl = _parse_markdown_table(t_lines, body_style)
            if tbl is not None:
                story.append(Spacer(1, 4))
                story.append(tbl)
                story.append(Spacer(1, 6))
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(_clean_inline_markdown(stripped[2:].strip()), title_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(_clean_inline_markdown(stripped[3:].strip()), h2_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(_clean_inline_markdown(stripped[4:].strip()), h3_style))
        elif stripped.startswith(">"):
            q_text = stripped.lstrip("> ").strip()
            story.append(Paragraph(_clean_inline_markdown(q_text), quote_style))
        elif re.match(r"^[-*]\s+", stripped):
            b_text = re.sub(r"^[-*]\s+", "", stripped)
            story.append(Paragraph(f"&bull; {_clean_inline_markdown(b_text)}", bullet_style))
        elif re.match(r"^\d+\.\s+", stripped):
            story.append(Paragraph(_clean_inline_markdown(stripped), bullet_style))
        else:
            story.append(Paragraph(_clean_inline_markdown(stripped), body_style))

        i += 1

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return pdf_path


if __name__ == "__main__":
    out_pdf = export_markdown_to_pdf()
    print(f"Exported publication PDF: {out_pdf} ({os.path.getsize(out_pdf)} bytes)")
