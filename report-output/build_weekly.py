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
    center("No. 207, Kambipura, Mysore Road, Bengaluru – 560 074", 9, bold=True, after=3)
    # orange rule
    hr = doc.add_paragraph(); hr.paragraph_format.space_after = Pt(4)
    from vtu import para_border_bottom
    para_border_bottom(hr)


def field(label, value):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
    run_font(p.add_run(label + " "), 12, bold=True)
    run_font(p.add_run(value), 12)
    return p


WIDTHS_IN = [0.55, 0.95, 2.95, 0.85, 1.00]  # sums to 6.30in, fits 6.27in usable


def _fixed_grid(tbl, widths_in):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tblPr = tbl._tbl.tblPr
    # fixed layout
    layout = OxmlElement('w:tblLayout'); layout.set(qn('w:type'), 'fixed')
    tblPr.append(layout)
    # total preferred width
    total = int(sum(widths_in) * 1440)
    tblW = tblPr.find(qn('w:tblW'))
    if tblW is None:
        tblW = OxmlElement('w:tblW'); tblPr.append(tblW)
    tblW.set(qn('w:w'), str(total)); tblW.set(qn('w:type'), 'dxa')
    # grid columns
    grid = tbl._tbl.find(qn('w:tblGrid'))
    for gc in list(grid):
        grid.remove(gc)
    for w in widths_in:
        gc = OxmlElement('w:gridCol'); gc.set(qn('w:w'), str(int(w * 1440)))
        grid.append(gc)


def weekly_table(rows_data, start_no=1):
    from docx.shared import Twips
    tbl = doc.add_table(rows=1, cols=5); tbl.style = 'Table Grid'; tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.allow_autofit = False
    _fixed_grid(tbl, WIDTHS_IN)
    hdr = tbl.rows[0].cells
    for c, t in zip(hdr, ["S.No", "Date", "Discussed Topics", "Timings", "Signature of Guide"]):
        cp = c.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_font(cp.add_run(t), 12, bold=True)
    for i, topic in enumerate(rows_data):
        cells = tbl.add_row().cells
        cells[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_font(cells[0].paragraphs[0].add_run("%02d." % (start_no + i)), 11)
        run_font(cells[2].paragraphs[0].add_run(topic), 11)
        for cell in cells:
            for pp2 in cell.paragraphs:
                pp2.paragraph_format.line_spacing = 1.0
                pp2.paragraph_format.space_after = Pt(5)
                pp2.paragraph_format.space_before = Pt(1)
    # apply widths to every cell so Word/LibreOffice honour them
    for row in tbl.rows:
        for col, w in enumerate(WIDTHS_IN):
            row.cells[col].width = Twips(int(w * 1440))
    return tbl


def footer_row():
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8)
    from docx.enum.text import WD_TAB_ALIGNMENT
    sec = doc.sections[-1]
    usable = sec.page_width - sec.left_margin - sec.right_margin
    p.paragraph_format.tab_stops.add_tab_stop(usable, WD_TAB_ALIGNMENT.RIGHT)
    run_font(p.add_run("PROJECT COORDINATOR"), 12, bold=True)
    run_font(p.add_run("\tHOD"), 12, bold=True)


def weekly_page(week_no, rows, start_no, first=False):
    if not first:
        doc.add_page_break()
    letterhead()
    center("DEPARTMENT OF CSE – Cyber Security", 13, bold=True, after=6, before=2)
    field("Team Members:", TEAM)
    field("Project Title:", TITLE)
    field("Project Guide Name:", GUIDE)
    pp = doc.add_paragraph(); pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_font(pp.add_run("Project (Weekly Report) – Week %d" % week_no), 12, bold=True)
    run_font(pp.add_run("          Period: _______________"), 12, bold=True)
    pp.paragraph_format.space_before = Pt(4)
    pp.paragraph_format.space_after = Pt(6)
    weekly_table(rows, start_no=start_no)
    footer_row()


# ---- 14 weeks of activity (one page each) ----
WEEKS = [
    # Week 1
    [
        "Problem identification and finalization of project title; study of software supply-chain security.",
        "Literature survey on AI/ML-based threat detection and supply-chain attacks; reviewed reference papers.",
        "Studied recent real-world incidents (SolarWinds, Log4j, dependency-confusion) to frame the problem.",
        "Defined objectives, scope and overall system architecture; identified modules and data sources.",
        "Collected and analysed requirements; prepared functional and non-functional requirement specification.",
        "Prepared the project synopsis and got it reviewed by the guide.",
    ],
    # Week 2
    [
        "Designed the high-level system architecture and identified the major subsystems.",
        "Prepared use-case, data-flow and class diagrams for the proposed system.",
        "Finalised the technology stack (React + Vite front end, Python FastAPI back end, SQLite/Postgres).",
        "Set up the development environment, repository structure and version control (Git/GitHub).",
        "Defined coding standards, folder layout and API contract between front and back ends.",
        "Reviewed the design and diagrams with the guide and incorporated feedback.",
    ],
    # Week 3
    [
        "Designed the database schema for packages, dependencies, threats, alerts and logs.",
        "Created the database tables and relationships; added seed/reference data.",
        "Implemented the SBOM (Software Bill of Materials) data model and ingestion format.",
        "Built the event-ingestion module to receive and store supply-chain events.",
        "Implemented the data-processing and feature-extraction pipeline.",
        "Unit-tested the ingestion and storage layer; fixed schema issues.",
    ],
    # Week 4
    [
        "Collected and prepared the training dataset (≈6,000 labelled samples).",
        "Performed data cleaning, normalisation and handling of missing values.",
        "Carried out feature engineering for package and dependency metadata.",
        "Split the dataset into training, validation and test sets.",
        "Performed exploratory data analysis and visualised feature distributions.",
        "Documented the dataset description and preprocessing steps.",
    ],
    # Week 5
    [
        "Studied and selected the threat-classification algorithm (XGBoost).",
        "Trained the XGBoost model on the prepared dataset.",
        "Tuned hyper-parameters using validation data and cross-validation.",
        "Evaluated the model using accuracy, precision, recall and F1-score.",
        "Serialized and saved the trained model for back-end integration.",
        "Reviewed model results with the guide and planned improvements.",
    ],
    # Week 6
    [
        "Implemented the Isolation Forest anomaly-detection module.",
        "Integrated anomaly scores with the threat-classification output.",
        "Designed and implemented the rule-based risk-assessment engine.",
        "Combined ML output and rules into a unified risk-scoring mechanism.",
        "Tested the detection pipeline on sample malicious and benign events.",
        "Analysed false-positive / false-negative cases and tuned thresholds.",
    ],
    # Week 7
    [
        "Exposed the trained models through FastAPI back-end endpoints.",
        "Implemented REST APIs for threats, alerts, packages and SBOM data.",
        "Added request validation, error handling and logging to the back end.",
        "Wrote API documentation and tested endpoints using Postman.",
        "Implemented pagination and filtering for large result sets.",
        "Integration-tested the back end with sample front-end requests.",
    ],
    # Week 8
    [
        "Set up the React + Vite front-end project and routing.",
        "Built the main layout, navigation and reusable UI components.",
        "Implemented the Digital-Shadow dashboard with summary cards and charts.",
        "Connected the dashboard to the back-end APIs and displayed live data.",
        "Added loading, empty and error states to the UI.",
        "Reviewed the UI with the guide and refined the design.",
    ],
    # Week 9
    [
        "Built the Alerts page to list and filter detected threats.",
        "Implemented alert-detail views with risk score and explanation.",
        "Developed the SBOM explorer to browse packages and dependencies.",
        "Added search, sort and filter capabilities across the views.",
        "Implemented severity-based colour coding and status indicators.",
        "Tested the front-end views with real back-end data.",
    ],
    # Week 10
    [
        "Implemented real-time event streaming using WebSockets.",
        "Pushed live threat alerts from the back end to the dashboard.",
        "Handled reconnection, buffering and ordering of streamed events.",
        "Verified real-time updates under continuous event load.",
        "Measured and tuned end-to-end detection latency.",
        "Demonstrated the real-time flow to the guide.",
    ],
    # Week 11
    [
        "Implemented JWT-based authentication for the application.",
        "Added role-based access control (RBAC) for admin and analyst roles.",
        "Secured API endpoints and protected front-end routes.",
        "Implemented session handling, token refresh and logout.",
        "Reviewed the application for common security vulnerabilities.",
        "Tested the authentication and authorization flows.",
    ],
    # Week 12
    [
        "Prepared unit test cases for back-end modules and ran them.",
        "Performed integration testing across ingestion, detection and UI.",
        "Conducted system and acceptance testing against requirements.",
        "Logged, triaged and fixed the defects found during testing.",
        "Re-evaluated the ML models and recorded final performance metrics.",
        "Prepared the test report and summary of results.",
    ],
    # Week 13
    [
        "Performed performance and load testing of the system.",
        "Optimised database queries and API response times.",
        "Captured result screenshots and sample detection outputs.",
        "Tabulated comparative results (accuracy, precision, recall, F1).",
        "Validated the end-to-end workflow with representative scenarios.",
        "Reviewed the results and analysis with the guide.",
    ],
    # Week 14
    [
        "Prepared the final project report in the prescribed VTU format.",
        "Compiled results, diagrams, screenshots and references.",
        "Prepared the project presentation and demonstration.",
        "Carried out final review and proofreading of the documentation.",
        "Incorporated the guide's final corrections and suggestions.",
        "Submitted the final report and documentation.",
    ],
]

serial = 1
for idx, rows in enumerate(WEEKS):
    weekly_page(idx + 1, rows, start_no=serial, first=(idx == 0))
    serial += len(rows)

doc.save(os.path.join(os.path.dirname(__file__), "Weekly_Report.docx"))
print("Weekly_Report.docx saved — %d weekly pages" % len(WEEKS))
