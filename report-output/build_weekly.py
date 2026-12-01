# -*- coding: utf-8 -*-
import os
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import vtu
from vtu import new_document, run_font

TITLE = "Proactive AI-driven Supply Chain Security with Real-Time Threat Detection"
TEAM = "Amrutha K A (1AH23CY006), Madhushree R (1AH23CY023), Tarun J (1AH23CY054), Varshith M S (1AH23CY056)"
GUIDE = "Dr. Athulya M S"

doc = new_document()


def center(text, size=12, bold=False, italic=False, color=None, after=2, before=0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.line_spacing = 1.0
    run_font(p.add_run(text), size=size, bold=bold, italic=italic, color=color)
    return p


def letterhead():
    # logo + college header
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(os.path.join(vtu.MEDIA, "image2.jpeg"), width=Inches(0.8))
    center("Moogambigai Charitable and Educational Trust", 11, bold=True, italic=True, color=(0x1F, 0x3B, 0x73))
    center("Dr. ACS COLLEGE OF ENGINEERING", 18, bold=True, color=(0x8B, 0, 0))
    center("An Autonomous Institution", 11, bold=True, italic=True, color=(0x1F, 0x3B, 0x73))
    center("Under VTU Belagavi, Approved by AICTE, UGC & GoK", 9, bold=True)
    center("No. 207, Kambipura, Mysore Road, Bengaluru – 560 074", 9, bold=True, after=6)
    # orange rule
    hr = doc.add_paragraph(); hr.paragraph_format.space_after = Pt(6)
    from vtu import para_border_bottom
    para_border_bottom(hr)


def field(label, value):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(8)
    run_font(p.add_run(label + " "), 12, bold=True)
    run_font(p.add_run(value), 12)
    return p


def weekly_table(rows_data, start_no=1):
    tbl = doc.add_table(rows=1, cols=5); tbl.style = 'Table Grid'; tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for c, t in zip(hdr, ["S.No", "Date", "Discussed Topics", "Timings", "Signature of Guide"]):
        cp = c.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_font(cp.add_run(t), 12, bold=True)
    widths = [0.6, 1.0, 3.0, 0.9, 1.3]
    for i, topic in enumerate(rows_data):
        cells = tbl.add_row().cells
        cells[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_font(cells[0].paragraphs[0].add_run("%02d." % (start_no + i)), 11)
        run_font(cells[2].paragraphs[0].add_run(topic), 11)
        # pad height
        cells[2].paragraphs[0].paragraph_format.space_after = Pt(8)
    for col, w in enumerate(widths):
        for cell in tbl.columns[col].cells:
            cell.width = Inches(w)
    return tbl


def footer_row():
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(20)
    from docx.enum.text import WD_TAB_ALIGNMENT
    sec = doc.sections[-1]
    usable = sec.page_width - sec.left_margin - sec.right_margin
    p.paragraph_format.tab_stops.add_tab_stop(usable, WD_TAB_ALIGNMENT.RIGHT)
    run_font(p.add_run("PROJECT COORDINATOR"), 12, bold=True)
    run_font(p.add_run("\tHOD"), 12, bold=True)


# ---- PAGE 1
letterhead()
center("DEPARTMENT OF CSE – Cyber Security", 13, bold=True, after=10, before=2)
field("Team Members:", TEAM)
field("Project Title:", TITLE)
field("Project Guide Name:", GUIDE)
pp = doc.add_paragraph(); pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_font(pp.add_run("Project (Weekly Report)"), 12, bold=True)
run_font(pp.add_run("          Period: _______________"), 12, bold=True)
pp.paragraph_format.space_after = Pt(8)
week1 = [
    "Problem identification and finalization of project title; study of software supply-chain security.",
    "Literature survey on AI/ML-based threat detection and supply-chain attacks; reviewed reference papers.",
    "Defined objectives, scope and overall system architecture; identified modules and data sources.",
    "Collected and analysed requirements; prepared functional and non-functional requirement specification.",
    "Designed system architecture, class, use-case and data-flow diagrams.",
    "Set up development environment (React + Vite front end, Python FastAPI back end).",
    "Implemented event ingestion and data-processing / feature-extraction modules.",
]
weekly_table(week1, start_no=1)
footer_row()

# ---- PAGE 2
doc.add_page_break()
letterhead()
center("DEPARTMENT OF CSE – Cyber Security", 13, bold=True, after=10, before=2)
field("Team Members:", TEAM)
field("Project Title:", TITLE)
field("Project Guide Name:", GUIDE)
pp = doc.add_paragraph(); pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_font(pp.add_run("Project (Weekly Report)"), 12, bold=True)
run_font(pp.add_run("          Period: _______________"), 12, bold=True)
pp.paragraph_format.space_after = Pt(8)
week2 = [
    "Prepared the dataset (6,000 samples) and database tables for packages, threats, alerts and logs.",
    "Trained XGBoost threat-classification model; integrated with the back end.",
    "Implemented Isolation Forest anomaly detection and rule-based risk assessment.",
    "Built the Digital-Shadow dashboard, alerts and SBOM explorer on the front end.",
    "Integrated real-time event stream using WebSockets; added JWT authentication with RBAC.",
    "Performed unit, integration and acceptance testing; evaluated models (accuracy, precision, recall, F1).",
    "Prepared results, screenshots, report and final documentation.",
]
weekly_table(week2, start_no=8)
footer_row()

doc.save(os.path.join(os.path.dirname(__file__), "Weekly_Report.docx"))
print("Weekly_Report.docx saved")
