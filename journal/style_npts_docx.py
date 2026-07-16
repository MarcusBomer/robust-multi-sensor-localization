#!/usr/bin/env python3
"""Apply a lightweight Navigation Positioning & Timing style to a Pandoc DOCX."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


TITLE_CN = "退化感知的激光雷达/惯性融合定位方法"
TITLE_EN = "Degradation-Aware Guarded Fusion for LiDAR/Inertial Localization"


def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic


def set_paragraph_fonts(paragraph, size=10.5, bold=None):
    for run in paragraph.runs:
        set_run_font(run, size=size, bold=bold)


def set_border(parent, edge, val="single", size="6", color="000000"):
    element = parent.find(qn(f"w:{edge}"))
    if element is None:
        element = OxmlElement(f"w:{edge}")
        parent.append(element)
    element.set(qn("w:val"), val)
    element.set(qn("w:sz"), size)
    element.set(qn("w:space"), "0")
    element.set(qn("w:color"), color)


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    set_border(borders, "top", "single", "8", "000000")
    set_border(borders, "bottom", "single", "8", "000000")
    for edge in ("left", "right", "insideH", "insideV"):
        set_border(borders, edge, "nil", "0", "FFFFFF")


def set_cell_bottom_border(cell):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    set_border(borders, "bottom", "single", "8", "000000")


def style_document(path: Path) -> None:
    doc = Document(path)

    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.2)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5)

    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            if style.font is not None:
                style.font.name = "Times New Roman"
                style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")

    for paragraph in section.header.paragraphs:
        paragraph.clear()

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if not fp.text.strip():
        run = fp.add_run("")
        set_run_font(run, size=9)

    caption_re = re.compile(r"^(图\d+|Fig\.\d+|表\d+|Tab\.\d+|算法\d+|Algorithm\s+\d+)")
    heading_re = re.compile(r"^(\d+(\.\d+)?\s|摘要$|Abstract$|参考文献$)")

    for idx, paragraph in enumerate(doc.paragraphs):
        text = paragraph.text.strip()
        paragraph.paragraph_format.first_line_indent = None
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.line_spacing = 1.15

        if idx == 0 or text in {TITLE_CN, TITLE_EN}:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_paragraph_fonts(paragraph, size=16 if text == TITLE_CN else 14, bold=True)
        elif text.startswith("廖声灿") or text.startswith("LIAO Shengcan"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_paragraph_fonts(paragraph, size=10.5)
        elif caption_re.match(text):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_paragraph_fonts(paragraph, size=9, bold=False)
            paragraph.paragraph_format.space_after = Pt(2)
        elif heading_re.match(text):
            set_paragraph_fonts(paragraph, size=11, bold=True)
        else:
            set_paragraph_fonts(paragraph, size=10.5)

    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(table)
        for row_idx, row in enumerate(table.rows):
            for col_idx, cell in enumerate(row.cells):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if len(row.cells) == 4:
                    widths = [Cm(3.1), Cm(2.6), Cm(2.0), Cm(8.5)]
                    cell.width = widths[col_idx]
                if row_idx == 0:
                    set_cell_bottom_border(cell)
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == len(row.cells) - 1 and row_idx > 0 else WD_ALIGN_PARAGRAPH.CENTER
                    set_paragraph_fonts(paragraph, size=9, bold=(row_idx == 0))

    doc.save(path)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: style_npts_docx.py <docx>", file=sys.stderr)
        return 2
    style_document(Path(sys.argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
