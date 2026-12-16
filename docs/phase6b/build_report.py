"""Create the editable lab report from its text and replayed assets."""

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from report_assets import HERE, ROOT, read


TITLE = ("Autonomous Delivery Agent under Uncertainty\n"
         "and Competition: A CMS-Seeded Evaluation")
ABSTRACT = (
    "We study multi-stop delivery in a 23 × 23 city generated from three student CMS identifiers. "
    "The agent navigates weighted terrain and obstacles with two assigned movement rules, "
    "Teleport Tunnels and Wind Drift, and an independently configurable proposed fragile-parcel surcharge. "
    "Six classical searches share a position-and-delivery-state model. Our A* heuristic combines "
    "directed relaxed distances with a minimum spanning tree. Across 30 full-city placement variations, "
    "it retained the uniform-cost solution cost and reduced mean expansions from 7,122 to 611. "
    "A deterministic local game uses Minimax and Alpha–Beta, while a stochastic simulator executes moves "
    "and replans after slips. Ordered Alpha–Beta saved 74.75% of visited nodes at depth 5 on average. "
    "Cost-focused weight tuning increased observed stochastic holdout wins from 18 to 22 of 30. "
    "A local Qwen3 dispatcher calls the same route planner and simulator. Validation raised scored "
    "success from 17/20 to 19/20 on official requests and from 24/30 to 27/30 on generated cases "
    "relative to replay of recorded proposals. Preserved measurements, verified routes and stamped "
    "tool traces support one-command evidence reproduction."
)
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
WIDTH = 7
REPORT_NAME = "CS370_AI_OEL_Lab_Report"


def settings(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = section.right_margin = Inches(.75)
    section.top_margin = section.bottom_margin = Inches(.75)
    section.footer_distance = Inches(.35)
    cols = section._sectPr.find(qn("w:cols"))
    cols.set(qn("w:num"), "1")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    number = OxmlElement("w:fldSimple")
    number.set(qn("w:instr"), "PAGE")
    footer._p.append(number)


def style(doc, name, size, *, alignment=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=0,
          keep=False, bold=False, spacing=1.05):
    styles = doc.styles
    if name not in styles:
        from docx.enum.style import WD_STYLE_TYPE
        styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH, builtin=False)
    s = styles[name]
    s.font.name = "Times New Roman"
    fonts = s.element.rPr.rFonts
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{attr}"), None)
    s.font.size = Pt(size)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.font.bold = bold
    s.font.italic = False
    p = s.paragraph_format
    p.alignment = alignment
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.first_line_indent = Inches(0)
    p.line_spacing = spacing
    p.keep_with_next = keep
    p.widow_control = True


def configure(doc):
    center = WD_ALIGN_PARAGRAPH.CENTER
    style(doc, "Title", 22, alignment=center, after=10, keep=True, bold=True)
    title_p = doc.styles["Title"].element.pPr
    border = title_p.find(qn("w:pBdr"))
    if border is not None:
        title_p.remove(border)
    style(doc, "Author", 11, alignment=center, after=4, keep=True)
    style(doc, "Affiliation", 11, alignment=center, after=10, keep=True)
    style(doc, "Normal", 10.5, after=4)
    style(doc, "Heading 1", 15, before=10, after=4, keep=True, bold=True)
    style(doc, "Heading 2", 12, before=6, after=3, keep=True, bold=True)
    style(doc, "Equation", 11, alignment=center, before=2, after=5)
    style(doc, "Table Title", 10, before=7, after=2, keep=True, bold=True)
    style(doc, "Table Cell", 10, spacing=1.05)
    style(doc, "Table Stamp", 9, after=4, keep=True)
    style(doc, "Figure Caption", 10, before=3, after=8)
    style(doc, "Figure Image", 10, alignment=center, before=6, keep=True)
    style(doc, "Reference", 10, after=4)
    style(doc, "Footer", 10, alignment=center)


def set_border(element, side, color, weight):
    border = OxmlElement(f"w:{side}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), str(weight))
    border.set(qn("w:color"), color)
    element.append(border)


def place_table(doc, record, number):
    doc.add_paragraph(f'Table {ROMAN[number - 1]}. {record["title"]}', "Table Title")
    doc.add_paragraph(record["output_label"], "Table Stamp")
    headers = record["headers"]
    rows = record["rows"]
    widths = record["widths"]
    if headers == ["ID", "Request"]:
        # Print the twenty short prompts as two indexed groups within one table.
        headers = headers * 2
        midpoint = len(rows) // 2
        rows = [first + second for first, second in zip(rows[:midpoint], rows[midpoint:])]
        widths = [.045, .455, .045, .455]
    table = doc.add_table(rows=0, cols=len(headers))
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders = OxmlElement("w:tblBorders")
    set_border(borders, "top", "252525", 8)
    set_border(borders, "bottom", "252525", 8)
    set_border(borders, "insideH", "D5DADF", 3)
    table._tbl.tblPr.append(borders)
    margins = OxmlElement("w:tblCellMar")
    for side, width in (("top", 30), ("bottom", 30), ("left", 90), ("right", 90)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(width))
        node.set(qn("w:type"), "dxa")
        margins.append(node)
    table._tbl.tblPr.append(margins)
    for col, portion in zip(table.columns, widths):
        col.width = Inches(WIDTH * portion)
    rows = [headers, *rows]
    for i, values in enumerate(rows):
        tr = table.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(tr.cells, values)):
            cell.width = table.columns[j].width
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = "Table Cell"
            p.paragraph_format.keep_with_next = i == 0
            if j and headers[j] != "Request" and len(headers) > 2:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if "\n" in value:
                separator = " / " if "\n" in headers[j] or j == 0 else " "
                value = value.replace("\n", separator)
            run = p.add_run(value)
            run.bold = i == 0
            if i == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "EDF0F2")
                cell._tc.get_or_add_tcPr().append(shading)


def place_equation(doc, content):
    body, separator, number = content.rpartition("     ")
    if not separator:
        return doc.add_paragraph(content, "Equation")
    p = doc.add_paragraph(style="Equation")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH / 2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    # Braces delimit a true Word subscript on operators in the editable source.
    prefix, start, rest = body.partition("{_")
    p.add_run(prefix)
    if start:
        subscript, suffix = rest.split("}", maxsplit=1)
        p.add_run(subscript).font.subscript = True
        p.add_run(suffix)
    p.add_run("\t" + number)
    return p


def build():
    batch = ROOT / "experiments" / "output" / "phase6a"
    assets = batch / "phase6b_assets"
    members = read(ROOT / "config" / "members.json")
    stamp = " • ".join(f"{name} ({cms})" for name, cms in members)
    doc = Document()
    configure(doc)
    doc.core_properties.title = TITLE.replace("\n", " ")
    doc.core_properties.author = ", ".join(name for name, _ in members)
    doc.core_properties.subject = "CS-370 Artificial Intelligence Open Ended Lab, Fall 2026"
    settings(doc.sections[0])
    doc.add_paragraph("CS-370 Artificial Intelligence Open Ended Lab Report", "Author")
    doc.add_paragraph(TITLE, "Title")
    doc.add_paragraph(stamp, "Author")
    doc.add_paragraph("Military College of Signals, National University of Sciences and Technology\n"
                      "CS-370 Artificial Intelligence • Fall 2026", "Affiliation")
    doc.add_paragraph("Abstract", "Heading 1")
    doc.add_paragraph(ABSTRACT)
    terms = doc.add_paragraph()
    terms.add_run("Keywords  ").bold = True
    terms.add_run("Autonomous agents, heuristic search, A*, Alpha–Beta pruning, "
                  "stochastic simulation, large language models, route planning.")

    table_number = 0
    lines = (HERE / "report.txt").read_text(encoding="utf-8").splitlines()
    figure_lines = [line for line in lines if line.startswith("% ")]
    for line in lines:
        if not line:
            continue
        if line.startswith("@"):
            table_number += 1
            place_table(doc, read(assets / (line[1:] + ".json")), table_number)
        elif line.startswith("% "):
            if line != figure_lines[0]:
                continue
            p = doc.add_paragraph(style="Figure Image")
            for number, figure in enumerate(figure_lines, 1):
                name = figure[2:].split(" | ", maxsplit=1)[0]
                if number > 1:
                    p.add_run("    ")
                width = 3.15 if name == "architecture" else 3.55
                p.add_run().add_picture(str(assets / f"{name}.png"), width=Inches(width))
            for number, figure in enumerate(figure_lines, 1):
                caption = figure.split(" | ", maxsplit=1)[1]
                position = "Left" if number == 1 else "Right"
                caption_p = doc.add_paragraph(f"Figure {number}. {position}. {caption}\n{stamp}", "Figure Caption")
                caption_p.paragraph_format.keep_with_next = number == 1
        else:
            marker, _, content = line.partition(" ")
            types = {"#": "Heading 1", "##": "Heading 2", "!": "Equation", "&": "Reference"}
            p = (place_equation(doc, content) if marker == "!" else
                 doc.add_paragraph(content if marker in types else line, types.get(marker, "Normal")))
            if marker == "&":
                p.paragraph_format.left_indent = Inches(.14)
                p.paragraph_format.first_line_indent = Inches(-.14)
    doc.save(HERE / f"{REPORT_NAME}.docx")


if __name__ == "__main__":
    build()
