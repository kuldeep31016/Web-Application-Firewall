"""Shared helpers to build VTU / ACS College B.E. project documents in the
reference 'Final Report' format (page border, running header, footer,
justified Times New Roman, roman front matter, arabic body)."""
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MEDIA = os.path.join(os.path.dirname(__file__), "media")
FONT = "Times New Roman"


# ---------- low level xml helpers ----------
def _set(el, tag, **attrs):
    child = OxmlElement(tag)
    for k, v in attrs.items():
        child.set(qn(k), str(v))
    el.append(child)
    return child


def page_border(section):
    """Add a boxed double-line page border like the reference."""
    sectPr = section._sectPr
    pgBorders = OxmlElement('w:pgBorders')
    pgBorders.set(qn('w:offsetFrom'), 'page')
    for edge in ('top', 'left', 'bottom', 'right'):
        b = OxmlElement('w:' + edge)
        b.set(qn('w:val'), 'double')
        b.set(qn('w:sz'), '4')
        b.set(qn('w:space'), '24')
        b.set(qn('w:color'), '000000')
        pgBorders.append(b)
    sectPr.append(pgBorders)


def page_number_field(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'), 'begin')
    instr = OxmlElement('w:instrText'); instr.set(qn('xml:space'), 'preserve'); instr.text = ' PAGE '
    fldChar2 = OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1); run._r.append(instr); run._r.append(fldChar2)
    return run


def set_page_numbering(section, fmt=None, start=None):
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn('w:pgNumType'))
    if pgNumType is None:
        pgNumType = OxmlElement('w:pgNumType'); sectPr.append(pgNumType)
    if fmt:
        pgNumType.set(qn('w:fmt'), fmt)
    if start is not None:
        pgNumType.set(qn('w:start'), str(start))


def para_border_bottom(paragraph):
    p = paragraph._p
    pPr = p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'thickThinSmallGap')
    bottom.set(qn('w:sz'), '12')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '000000')
    pbdr.append(bottom)
    pPr.append(pbdr)


def para_border_top(paragraph):
    p = paragraph._p
    pPr = p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    top = OxmlElement('w:top')
    top.set(qn('w:val'), 'thinThickSmallGap')
    top.set(qn('w:sz'), '12')
    top.set(qn('w:space'), '1')
    top.set(qn('w:color'), '000000')
    pbdr.append(top)
    pPr.append(pbdr)


# ---------- document factory ----------
def new_document():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = FONT
    style.font.size = Pt(12)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn('w:ascii'), FONT); rfonts.set(qn('w:hAnsi'), FONT); rfonts.set(qn('w:cs'), FONT)
    pf = style.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(0)
    sec = doc.sections[0]
    sec.page_height = Inches(11.69); sec.page_width = Inches(8.27)  # A4
    sec.top_margin = Inches(1.0); sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0); sec.right_margin = Inches(1.0)
    sec.header_distance = Inches(0.5); sec.footer_distance = Inches(0.5)
    page_border(sec)
    return doc


def run_font(run, size=12, bold=False, italic=False, color=None, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn('w:ascii'), name); rfonts.set(qn('w:hAnsi'), name); rfonts.set(qn('w:cs'), name)


# ---------- content helpers ----------
def body(doc, text, size=12, align='justify', space_after=10, space_before=0,
         bold=False, italic=False):
    p = doc.add_paragraph()
    a = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY, 'left': WD_ALIGN_PARAGRAPH.LEFT,
         'center': WD_ALIGN_PARAGRAPH.CENTER, 'right': WD_ALIGN_PARAGRAPH.RIGHT}[align]
    p.alignment = a
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    r = p.add_run(text)
    run_font(r, size=size, bold=bold, italic=italic)
    return p


def runs_para(doc, parts, align='justify', space_after=10, space_before=0):
    """parts = list of (text, dict-of-opts)."""
    p = doc.add_paragraph()
    a = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY, 'left': WD_ALIGN_PARAGRAPH.LEFT,
         'center': WD_ALIGN_PARAGRAPH.CENTER, 'right': WD_ALIGN_PARAGRAPH.RIGHT}[align]
    p.alignment = a
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    for text, opts in parts:
        r = p.add_run(text)
        run_font(r, **opts)
    return p


def bullet(doc, text, size=12, bold_lead=None):
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if bold_lead:
        r = p.add_run(bold_lead); run_font(r, size=size, bold=True)
        r2 = p.add_run(text); run_font(r2, size=size)
    else:
        r = p.add_run(text); run_font(r, size=size)
    return p


def chapter_title(doc, number, title, new_page=True):
    if new_page:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("CHAPTER %s" % number); run_font(r, size=14, bold=False)
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(6); p2.paragraph_format.space_after = Pt(16)
    r2 = p2.add_run(title); run_font(r2, size=18, bold=True)


def section_heading(doc, text, size=14, space_before=10, space_after=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text); run_font(r, size=size, bold=True)
    return p


def sub_heading(doc, text, size=12.5, space_before=8, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text); run_font(r, size=size, bold=True)
    return p


def add_figure(doc, image_name, width_in=5.6, caption=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)
    run = p.add_run()
    run.add_picture(os.path.join(MEDIA, image_name), width=Inches(width_in))
    if caption:
        c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(12)
        r = c.add_run(caption); run_font(r, size=11, bold=True)


def heading_footer_body(doc, title_text, dept_line):
    """Configure the body section header/footer (title header + dept/year/page)."""
    sec = doc.sections[-1]
    sec.different_first_page_header_footer = False
    # header
    sec.header.is_linked_to_previous = False
    h = sec.header.paragraphs[0]
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = h.add_run(title_text); run_font(hr, size=10, bold=True)
    para_border_bottom(h)
    # footer: left dept, center year, right page  -> use tab stops
    sec.footer.is_linked_to_previous = False
    f = sec.footer.paragraphs[0]
    para_border_top(f)
    # tab stops at center and right
    from docx.enum.text import WD_TAB_ALIGNMENT
    tabs = f.paragraph_format.tab_stops
    usable = sec.page_width - sec.left_margin - sec.right_margin
    tabs.add_tab_stop(Emu(int(usable/2)), WD_TAB_ALIGNMENT.CENTER)
    tabs.add_tab_stop(Emu(int(usable)), WD_TAB_ALIGNMENT.RIGHT)
    rL = f.add_run(dept_line); run_font(rL, size=10, bold=True)
    rT = f.add_run("\t" + "2026-27"); run_font(rT, size=10, bold=True)
    f.add_run("\t")
    page_number_field(f)
    for r in f.runs:
        run_font(r, size=10, bold=True)
