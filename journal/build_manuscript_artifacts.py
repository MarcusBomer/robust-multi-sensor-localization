#!/usr/bin/env python3
"""Build journal DOCX/PDF artifacts without pandoc, xelatex, or soffice.

This fallback exporter intentionally covers the manuscript's common Markdown
surface: headings, paragraphs, pipe tables, images, simple code blocks, and
page-break markers. It is not a full Markdown engine, but it makes the latest
Markdown source reviewable on machines where the original external toolchain is
not installed.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "daogf_npts_manuscript.md"
SUPPLEMENT = ROOT / "reproducibility_supplement.md"
COVER = ROOT / "cover_letter.md"
PANDOC_HEADER = ROOT / "pandoc_npts_pdf_header.tex"
PANDOC_FILTER = ROOT / "npts_pdf_filter.lua"
_AUTO = object()


@dataclass(frozen=True)
class Block:
    kind: str
    text: str = ""
    level: int = 0
    rows: tuple[tuple[str, ...], ...] = ()


def _strip_inline(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("__", "")
    text = text.replace("`", "")
    return text.strip()


def _image_target(text: str) -> str | None:
    match = re.match(r"!\[[^\]]*\]\(([^)]+)\)", text.strip())
    return match.group(1) if match else None


def _is_table_sep(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def _parse_table(lines: list[str], start: int) -> tuple[Block, int]:
    raw_rows: list[tuple[str, ...]] = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        if not _is_table_sep(lines[i]):
            cells = tuple(_strip_inline(cell) for cell in lines[i].strip().strip("|").split("|"))
            raw_rows.append(cells)
        i += 1
    width = max((len(row) for row in raw_rows), default=0)
    rows = tuple(tuple(list(row) + [""] * (width - len(row))) for row in raw_rows)
    return Block(kind="table", rows=rows), i


def parse_markdown(path: Path) -> list[Block]:
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[Block] = []
    para: list[str] = []
    in_code = False
    code_lines: list[str] = []
    code_lang = ""

    def flush_para() -> None:
        nonlocal para
        if para:
            blocks.append(Block(kind="paragraph", text=_strip_inline(" ".join(para))))
            para = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                if code_lang in ("{=openxml}", "{=latex}") and any("page" in s.lower() or "newpage" in s for s in code_lines):
                    blocks.append(Block(kind="pagebreak"))
                elif code_lines:
                    blocks.append(Block(kind="code", text="\n".join(code_lines)))
                in_code = False
                code_lines = []
                code_lang = ""
            else:
                flush_para()
                in_code = True
                code_lang = stripped[3:].strip()
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not stripped:
            flush_para()
            i += 1
            continue

        target = _image_target(stripped)
        if target:
            flush_para()
            blocks.append(Block(kind="image", text=target))
            i += 1
            continue

        if stripped.startswith("|"):
            flush_para()
            block, i = _parse_table(lines, i)
            if block.rows:
                blocks.append(block)
            continue

        heading = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading:
            flush_para()
            blocks.append(Block(kind="heading", level=len(heading.group(1)), text=_strip_inline(heading.group(2))))
            i += 1
            continue

        para.append(stripped)
        i += 1

    flush_para()
    return blocks


def _set_run_font(run, *, size: float = 10.5, bold: bool = False) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    run.font.size = Pt(size)
    run.bold = bold


def _setup_docx(doc: Document) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    section = doc.sections[0]
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(4)


def build_docx(source: Path, out_path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    doc = Document()
    _setup_docx(doc)
    for block in parse_markdown(source):
        if block.kind == "heading":
            level = min(max(block.level, 1), 4)
            paragraph = doc.add_heading(level=level)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
            run = paragraph.add_run(block.text)
            _set_run_font(run, size=16 if level == 1 else 12, bold=True)
        elif block.kind == "paragraph":
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(block.text)
            _set_run_font(run)
        elif block.kind == "code":
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(block.text)
            run.font.name = "Courier New"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
            run.font.size = Pt(8.5)
        elif block.kind == "table":
            table = doc.add_table(rows=len(block.rows), cols=len(block.rows[0]))
            table.style = "Table Grid"
            for r, row in enumerate(block.rows):
                for c, cell in enumerate(row):
                    paragraph = table.cell(r, c).paragraphs[0]
                    run = paragraph.add_run(cell)
                    _set_run_font(run, size=8.5, bold=(r == 0))
        elif block.kind == "image":
            image_path = (source.parent / block.text).resolve()
            if image_path.exists():
                doc.add_picture(str(image_path), width=Cm(14.5))
        elif block.kind == "pagebreak":
            doc.add_page_break()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)


def _pdf_styles():
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    base = ParagraphStyle(
        "BaseCJK",
        parent=styles["Normal"],
        fontName="STSong-Light",
        fontSize=9,
        leading=12,
        alignment=TA_LEFT,
        spaceAfter=5,
    )
    heading = ParagraphStyle(
        "HeadingCJK",
        parent=base,
        fontSize=13,
        leading=16,
        spaceBefore=8,
        spaceAfter=6,
        alignment=TA_LEFT,
    )
    title = ParagraphStyle(
        "TitleCJK",
        parent=heading,
        fontSize=16,
        leading=20,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    code = ParagraphStyle(
        "CodeCJK",
        parent=base,
        fontName="Courier",
        fontSize=7,
        leading=9,
    )
    return base, heading, title, code


def _para(text: str, style: ParagraphStyle) -> Paragraph:
    from reportlab.platypus import Paragraph

    return Paragraph(html.escape(text).replace("\n", "<br/>"), style)


def build_pdf(source: Path, out_path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle

    base, heading, title, code = _pdf_styles()
    story = []
    page_width = A4[0] - 4.0 * cm
    for block in parse_markdown(source):
        if block.kind == "heading":
            story.append(_para(block.text, title if block.level == 1 else heading))
        elif block.kind == "paragraph":
            story.append(_para(block.text, base))
        elif block.kind == "code":
            story.append(_para(block.text, code))
        elif block.kind == "table":
            data = [[_para(cell, base) for cell in row] for row in block.rows]
            col_width = page_width / max(len(block.rows[0]), 1)
            table = Table(data, colWidths=[col_width] * len(block.rows[0]), repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.extend([table, Spacer(1, 6)])
        elif block.kind == "image":
            image_path = (source.parent / block.text).resolve()
            if image_path.exists():
                img = Image(str(image_path))
                scale = min(page_width / img.drawWidth, 10.0 * cm / img.drawHeight, 1.0)
                img.drawWidth *= scale
                img.drawHeight *= scale
                story.extend([img, Spacer(1, 6)])
        elif block.kind == "pagebreak":
            story.append(PageBreak())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
    )
    doc.build(story)


def select_pdf_build_mode(
    *,
    pandoc_path: str | None | object = _AUTO,
    xelatex_path: str | None | object = _AUTO,
) -> str:
    """Choose the highest-quality available PDF build path."""
    pandoc_path = shutil.which("pandoc") if pandoc_path is _AUTO else pandoc_path
    xelatex_path = shutil.which("xelatex") if xelatex_path is _AUTO else xelatex_path
    if pandoc_path and xelatex_path:
        return "pandoc_xelatex"
    return "reportlab_fallback"


def build_pdf_with_pandoc(source: Path, out_path: Path) -> None:
    """Render a manuscript PDF through Pandoc and XeLaTeX."""
    cmd = [
        "pandoc",
        str(source),
        "--from",
        "markdown+raw_tex+tex_math_single_backslash+tex_math_dollars",
        "--pdf-engine=xelatex",
        "--include-in-header",
        str(PANDOC_HEADER),
        "--lua-filter",
        str(PANDOC_FILTER),
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    docx_outputs = []
    docx_errors = []
    for source, target in (
        (MANUSCRIPT, ROOT / "daogf_npts_manuscript.docx"),
        (SUPPLEMENT, ROOT / "reproducibility_supplement.docx"),
        (COVER, ROOT / "cover_letter.docx"),
    ):
        try:
            build_docx(source, target)
            docx_outputs.append(str(target.relative_to(ROOT.parent)))
        except ModuleNotFoundError as exc:
            docx_errors.append(f"{target.name}: missing optional dependency {exc.name}")

    pdf_path = ROOT / "daogf_npts_manuscript.pdf"
    pdf_mode = select_pdf_build_mode()
    if pdf_mode == "pandoc_xelatex":
        build_pdf_with_pandoc(MANUSCRIPT, pdf_path)
    else:
        build_pdf(MANUSCRIPT, pdf_path)
    report = {
        "builder": "journal/build_manuscript_artifacts.py",
        "pdf_build_mode": pdf_mode,
        "external_tools_required": ["pandoc", "xelatex"] if pdf_mode == "pandoc_xelatex" else [],
        "outputs": ["journal/daogf_npts_manuscript.pdf", *docx_outputs],
        "docx_errors": docx_errors,
        "visual_qa": "not_run_soffice_missing",
    }
    (ROOT / "artifact_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
