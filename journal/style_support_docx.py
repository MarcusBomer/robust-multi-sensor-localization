#!/usr/bin/env python3
"""Style supporting submission documents with a compact formal brief preset."""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


def set_run(run, size=11, bold=None, color=None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def set_para(paragraph, size=11, bold=None, color=None):
    for run in paragraph.runs:
        set_run(run, size=size, bold=bold, color=color)


def set_border(parent, edge, val="single", size="4", color="BFBFBF"):
    element = parent.find(qn(f"w:{edge}"))
    if element is None:
        element = OxmlElement(f"w:{edge}")
        parent.append(element)
    element.set(qn("w:val"), val)
    element.set(qn("w:sz"), size)
    element.set(qn("w:space"), "0")
    element.set(qn("w:color"), color)


def style_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        set_border(borders, edge)
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                set_para(paragraph, size=10, bold=(row_idx == 0))


def style_document(path: Path) -> None:
    doc = Document(path)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width = Cm(21.59)
    sec.page_height = Cm(27.94)
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(2.54)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(11)

    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER) and style.font is not None:
            style.font.name = "Calibri"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")

    for i, paragraph in enumerate(doc.paragraphs):
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style is not None else ""
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = 1.10
        if i == 0:
            set_para(paragraph, size=16, bold=True, color="2E74B5")
        elif style_name.startswith("Heading 1"):
            set_para(paragraph, size=16, bold=True, color="2E74B5")
        elif style_name.startswith("Heading 2"):
            set_para(paragraph, size=13, bold=True, color="2E74B5")
        elif style_name.startswith("Heading 3"):
            set_para(paragraph, size=12, bold=True, color="1F4D78")
        elif text.endswith("：") and len(text) < 20:
            set_para(paragraph, size=12, bold=True, color="1F4D78")
        else:
            set_para(paragraph)

    for table in doc.tables:
        style_table(table)

    doc.save(path)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: style_support_docx.py <docx> [...]", file=sys.stderr)
        return 2
    for arg in sys.argv[1:]:
        style_document(Path(arg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
