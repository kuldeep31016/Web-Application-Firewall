# -*- coding: utf-8 -*-
import os
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
import vtu
from vtu import (new_document, body, runs_para, bullet, chapter_title,
                 section_heading, sub_heading, add_figure, run_font,
                 page_border, set_page_numbering, page_number_field,
                 heading_footer_body)

TITLE = "Proactive AI-driven Supply Chain Security with Real-Time Threat Detection"
TITLE_CAPS = "PROACTIVE AI-DRIVEN SUPPLY CHAIN SECURITY WITH REAL-TIME THREAT DETECTION"
DEPT_FOOT = "DEPT OF CSE-CY, Dr.ACSCE"
TEAM = [("AMRUTHA K A", "1AH23CY006"), ("MADHUSHREE R", "1AH23CY023"),
        ("TARUN J", "1AH23CY054"), ("VARSHITH M S", "1AH23CY056")]

doc = new_document()


def center(text, size=12, bold=False, italic=False, color=None, after=6, before=0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text); run_font(r, size=size, bold=bold, italic=italic, color=color)
    return p


def img_center(name, width):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4); p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(os.path.join(vtu.MEDIA, name), width=Inches(width))


# ============================================================= TITLE PAGE
center("VISVESVARAYA TECHNOLOGICAL UNIVERSITY", 15, bold=True, color=(0x8B, 0x00, 0x00), before=6)
center("Jnana Sangama, Belagavi – 590018", 12, after=8)
img_center("image1.jpeg", 1.1)
center("PROJECT REPORT ON", 12, before=8, after=6)
center(TITLE_CAPS, 13, bold=True, after=10)
center("In partial fulfillment of the requirements for the award of the Degree of", 12, after=8)
center("Bachelor of Engineering", 14, bold=True, color=(0xC0, 0x00, 0x00), after=4)
center("In", 12, italic=True, bold=True, after=2)
center("CSE – CYBER SECURITY", 13, bold=True, color=(0x1F, 0x4E, 0x79), after=4)
center("By", 12, after=6)
# team table
t = doc.add_table(rows=0, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
for name, usn in TEAM:
    row = t.add_row().cells
    rp = row[0].paragraphs[0]; rr = rp.add_run(name); run_font(rr, 12, bold=True)
    up = row[1].paragraphs[0]; ur = up.add_run(usn); run_font(ur, 12, bold=True)
for cell in t.columns[0].cells: cell.width = Inches(3.2)
for cell in t.columns[1].cells: cell.width = Inches(1.8)
center("Under the guidance of", 12, before=10, after=4)
center("Dr. Athulya M S", 13, bold=True, color=(0x2E, 0x6B, 0x3E), after=2)
center("Associate Professor, Dept. of CSE – Cyber Security", 12, after=2)
center("Dr. ACS College of Engineering, Bangalore", 12, after=6)
img_center("image2.jpeg", 1.0)
center("DEPARTMENT OF CSE – CYBER SECURITY", 13, bold=True, color=(0x1F, 0x4E, 0x79), before=8, after=2)
center("Dr. ACS COLLEGE OF ENGINEERING", 13, bold=True, color=(0x8B, 0x00, 0x00), after=2)
center("MYSORE ROAD, BANGALORE-560074", 11, color=(0x8B, 0x00, 0x00), after=2)
center("2026-27", 12, after=2)

# ============================================================= CERTIFICATE
doc.add_page_break()
center("Dr. ACS COLLEGE OF ENGINEERING", 15, bold=True, before=6, after=2)
center("Kambipura, Mysore Road, Bangalore – 560074", 12, after=6)
img_center("image2.jpeg", 0.95)
center("DEPARTMENT OF CSE – CYBER SECURITY", 14, bold=True, before=6, after=10)
center("CERTIFICATE", 16, bold=True, after=12)
names_str = ", ".join("%s (%s)" % (n.title(), u) for n, u in TEAM)
body(doc, ("This is to certify that the project work entitled “%s” was carried out by %s, "
           "bonafide students of Dr. ACS College of Engineering in partial fulfillment for the award of "
           "Bachelor of Engineering in CSE – Cyber Security of the Visvesvaraya Technological University, "
           "Belagavi during the year 2026-27. It is certified that all corrections / suggestions indicated for "
           "the Internal Assessment have been incorporated in the report deposited in the departmental library. "
           "The project report has been approved as it satisfies the academic requirements in respect of project "
           "work prescribed for the said degree." % (TITLE, names_str)))
doc.add_paragraph().paragraph_format.space_after = Pt(18)
sig = doc.add_table(rows=2, cols=3)
labels = [("Signature of Guide", "Dr. Athulya M S"),
          ("Signature of HOD", "Dr. Nazneen Taj"),
          ("Signature of Principal", "Dr. Shylaja B S")]
for i, (lab, nm) in enumerate(labels):
    r0 = sig.cell(0, i).paragraphs[0]; run_font(r0.add_run(lab), 12, bold=False)
    r1 = sig.cell(1, i).paragraphs[0]; run_font(r1.add_run(nm), 12, bold=False)
doc.add_paragraph().paragraph_format.space_after = Pt(18)
ex = doc.add_table(rows=3, cols=3)
hdr = ex.rows[0].cells
for c, txt in zip(hdr, ["S No", "Name of the Examiners", "Signature with Date"]):
    run_font(c.paragraphs[0].add_run(txt), 12)
for i in range(1, 3):
    run_font(ex.cell(i, 0).paragraphs[0].add_run("%d." % i), 12)
    run_font(ex.cell(i, 1).paragraphs[0].add_run("___________________"), 12)

# ============================================================= DECLARATION
doc.add_page_break()
center("DECLARATION", 16, bold=True, after=14)
we = ", ".join("%s (%s)" % (n.title(), u) for n, u in TEAM)
body(doc, ("We, %s, hereby declare that this project report entitled “%s” is a record of original work "
           "carried out by us under the guidance of Dr. Athulya M S, Associate Professor, Department of "
           "CSE – Cyber Security, Dr. ACS College of Engineering, Bangalore, in partial fulfillment of the "
           "requirements of the degree of Bachelor of Engineering in CSE – Cyber Security of Visvesvaraya "
           "Technological University, Belagavi. We further declare that we have not submitted this report either in "
           "part or in full to any other university for the award of any degree. In keeping with the ethical practice "
           "in reporting scientific information, due acknowledgments have been made wherever the findings of others "
           "have been cited." % (we, TITLE)))
doc.add_paragraph().paragraph_format.space_after = Pt(24)
dt = doc.add_table(rows=0, cols=2); dt.alignment = WD_TABLE_ALIGNMENT.RIGHT
for name, usn in TEAM:
    row = dt.add_row().cells
    run_font(row[0].paragraphs[0].add_run(name), 12, bold=True)
    run_font(row[1].paragraphs[0].add_run(usn), 12, bold=True)
for cell in dt.columns[0].cells: cell.width = Inches(3.0)
for cell in dt.columns[1].cells: cell.width = Inches(1.8)
doc.add_paragraph().paragraph_format.space_after = Pt(18)
body(doc, "Place: Bangalore", space_after=4)
body(doc, "Date:")

# ============================================================= ACKNOWLEDGEMENT
doc.add_page_break()
center("ACKNOWLEDGEMENT", 16, bold=True, after=12)
body(doc, ("We take this opportunity to express our sincere gratitude and respect to Dr. ACS College of "
           "Engineering, Bengaluru, and Visvesvaraya Technological University, Belagavi, for providing us an "
           "opportunity to carry out our project as a part of our Bachelor of Engineering curriculum during the "
           "academic year 2026-27."))
body(doc, ("We express our deep regards to our honorable Chairman Dr. A C Shanmugam, for providing us an "
           "opportunity to fulfil our ambition in this prestigious institute."))
body(doc, ("We would like to express our immense gratitude to Dr. Shylaja B S, Principal, Dr. ACS College of "
           "Engineering, Bengaluru, for her timely help and inspiration during the tenure of the course."))
body(doc, ("We express our sincere regards and thanks to Dr. Nazneen Taj, Associate Professor and Head of the "
           "Department, CSE – Cyber Security, for the encouragement and support throughout the work."))
body(doc, ("With a profound sense of gratitude, we acknowledge the guidance, support and encouragement of our "
           "guide Dr. Athulya M S, Associate Professor, Department of CSE – Cyber Security, whose valuable "
           "guidance and constant support kept us motivated throughout the project."))
body(doc, ("We also thank all the teaching and non-teaching staff of the CSE – Cyber Security Department, who "
           "have helped us to complete the project in time."))
doc.add_paragraph().paragraph_format.space_after = Pt(10)
pteam = doc.add_paragraph(); pteam.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run_font(pteam.add_run("Project Team members:"), 12, bold=False)
at = doc.add_table(rows=0, cols=2); at.alignment = WD_TABLE_ALIGNMENT.RIGHT
for name, usn in TEAM:
    row = at.add_row().cells
    run_font(row[0].paragraphs[0].add_run(name), 11, bold=False)
    run_font(row[1].paragraphs[0].add_run(usn), 11, bold=False)
for cell in at.columns[0].cells: cell.width = Inches(3.0)
for cell in at.columns[1].cells: cell.width = Inches(1.6)

# ============================================================= SECTION: FRONT MATTER (roman)
fm = doc.add_section(WD_SECTION.NEW_PAGE)
fm.page_height = Inches(11.69); fm.page_width = Inches(8.27)
fm.top_margin = Inches(1.0); fm.bottom_margin = Inches(1.0)
fm.left_margin = Inches(1.0); fm.right_margin = Inches(1.0)
fm.header_distance = Inches(0.5); fm.footer_distance = Inches(0.5)
page_border(fm)
fm.header.is_linked_to_previous = False
fm.footer.is_linked_to_previous = False
ff = fm.footer.paragraphs[0]; ff.alignment = WD_ALIGN_PARAGRAPH.CENTER
page_number_field(ff)
for r in ff.runs: run_font(r, 11)
set_page_numbering(fm, fmt='lowerRoman', start=1)

# ---- ABSTRACT
center("ABSTRACT", 16, bold=True, after=12)
body(doc, ("Modern digital supply chains depend heavily on software libraries, third-party services, development "
           "tools, cloud infrastructure and other integrated systems. While this integration improves efficiency, "
           "collaboration and communication between suppliers, manufacturers, distributors and service providers, it "
           "also introduces a wide range of security risks such as insecure dependencies, malicious packages, harmful "
           "updates, compromised credentials and insecure integrations. Traditional, signature-based and rule-based "
           "security tools are often inflexible, rely on manual investigation of logs, and may fail to detect new or "
           "previously unseen threats, which delays response and makes it difficult to prioritize the most critical "
           "incidents."))
body(doc, ("This project presents a web-based system that proactively secures software supply chains by leveraging "
           "Artificial Intelligence, Machine Learning, event analysis and continuous threat monitoring. A working "
           "prototype was developed with a React (Vite) front end, a Python FastAPI back end, an event import service "
           "to simulate security telemetry, and a document store for persisting events and results. Collected data is "
           "validated and transformed into meaningful features, after which an XGBoost classifier categorizes threats, "
           "an Isolation Forest model detects anomalous behaviour, and deterministic security rules add further "
           "context. A risk-assessment engine assigns Low, Medium or High severity, raises alerts, and presents all "
           "findings on a central Digital-Shadow style Security Operations dashboard. The models are evaluated using "
           "accuracy, precision, recall and F1-score, enabling a transparent and extensible foundation for securing "
           "the software supply chain and for future validation with real-world data."))

# ---- TABLE OF CONTENTS
doc.add_page_break()
center("CONTENTS", 16, bold=True, after=12)
toc = doc.add_table(rows=0, cols=3)
toc_rows = [
    ("", "Abstract", "i"),
    ("", "Table of Contents", "ii"),
    ("", "List of Figures", "iv"),
    ("", "List of Tables", "v"),
    ("1.", "INTRODUCTION", "1-6"),
    ("", "1.1 Existing System", "2"),
    ("", "1.2 Proposed System", "2"),
    ("", "1.3 Motivation", "3"),
    ("", "1.4 Objectives of the Work", "4"),
    ("", "1.5 Scope of the Project", "4"),
    ("", "1.6 Organization of the Project Report", "5"),
    ("2.", "LITERATURE SURVEY", "7-12"),
    ("3.", "SYSTEM REQUIREMENT AND SPECIFICATION", "13-16"),
    ("", "3.1 System Analysis", "13"),
    ("", "3.2 Functional Requirements", "13"),
    ("", "3.3 Non-Functional Requirements", "14"),
    ("", "3.4 Tools and Technologies Required", "15"),
    ("4.", "SYSTEM DESIGN", "17-23"),
    ("", "4.1 Overall System Architecture", "17"),
    ("", "4.2 Input / Output Design", "18"),
    ("", "4.3 Object-Oriented Design", "19"),
    ("", "4.4 Algorithm", "23"),
    ("5.", "IMPLEMENTATION", "24-29"),
    ("", "5.1 Modules", "24"),
    ("", "5.2 Module Description", "24"),
    ("6.", "SYSTEM TESTING", "30-32"),
    ("", "6.1 Testing", "30"),
    ("", "6.2 Unit Testing", "31"),
    ("", "6.3 Integration Testing", "31"),
    ("", "6.4 Acceptance Testing", "32"),
    ("7.", "RESULTS", "33-38"),
    ("", "7.1 Project Workflow", "33"),
    ("", "7.2 Outcome of the Proposed Project", "34"),
    ("", "7.3 Screenshots", "35"),
    ("8.", "CONCLUSION AND FUTURE SCOPE", "39-40"),
    ("", "REFERENCES", "41"),
]
for c, title, pg in toc_rows:
    cells = toc.add_row().cells
    cells[0].width = Inches(0.6); cells[1].width = Inches(4.9); cells[2].width = Inches(0.8)
    run_font(cells[0].paragraphs[0].add_run(c), 12)
    bold = c != "" or title in ("Abstract", "Table of Contents", "List of Figures", "List of Tables")
    run_font(cells[1].paragraphs[0].add_run(title), 12, bold=(c != ""))
    pr = cells[2].paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_font(pr.add_run(pg), 12)

# ---- LIST OF FIGURES
doc.add_page_break()
center("LIST OF FIGURES", 16, bold=True, after=12)
lof = doc.add_table(rows=1, cols=3)
for c, txt in zip(lof.rows[0].cells, ["FIG. NO.", "FIGURE NAME", "PAGE NO."]):
    run_font(c.paragraphs[0].add_run(txt), 12, bold=True)
figs = [
    ("4.1", "Overall System Architecture", "17"),
    ("4.2", "Input / Output Design", "18"),
    ("4.3", "Class Diagram", "19"),
    ("4.4", "Use Case Diagram", "20"),
    ("4.5", "Sequence Diagram", "21"),
    ("4.6", "Transition Diagram", "21"),
    ("4.7", "Activity Diagram", "22"),
    ("4.8", "Data Flow Diagram", "22"),
    ("4.9", "Mathematical Expressions", "23"),
    ("7.1", "Project Workflow Diagram", "33"),
    ("7.2", "Login Page", "35"),
    ("7.3", "Security Monitoring Dashboard", "35"),
    ("7.4", "Dependency Security Analysis", "36"),
    ("7.5", "SBOM Explorer", "36"),
    ("7.6", "Real-Time Security Monitoring & Event Ingestion Stream", "37"),
    ("7.7", "Security Alerts and Incident Management", "37"),
    ("7.8", "Threat Intelligence and XGBoost Threat Classification", "38"),
    ("7.9", "Executive Software Supply Chain Security Report", "38"),
]
for n, nm, pg in figs:
    cells = lof.add_row().cells
    cells[0].width = Inches(1.0); cells[1].width = Inches(4.5); cells[2].width = Inches(1.0)
    run_font(cells[0].paragraphs[0].add_run(n), 12)
    run_font(cells[1].paragraphs[0].add_run(nm), 12)
    pr = cells[2].paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_font(pr.add_run(pg), 12)

# ---- LIST OF TABLES
doc.add_page_break()
center("LIST OF TABLES", 16, bold=True, after=12)
lot = doc.add_table(rows=1, cols=3)
for c, txt in zip(lot.rows[0].cells, ["TABLE NO.", "TABLE NAME", "PAGE NO."]):
    run_font(c.paragraphs[0].add_run(txt), 12, bold=True)
tbls = [("3.1", "Hardware Requirements", "15"),
        ("3.2", "Software Requirements", "16"),
        ("5.1", "Dataset Composition", "26")]
for n, nm, pg in tbls:
    cells = lot.add_row().cells
    cells[0].width = Inches(1.2); cells[1].width = Inches(4.3); cells[2].width = Inches(1.0)
    run_font(cells[0].paragraphs[0].add_run(n), 12)
    run_font(cells[1].paragraphs[0].add_run(nm), 12)
    pr = cells[2].paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_font(pr.add_run(pg), 12)

# ============================================================= SECTION: BODY (arabic + header/footer)
bd = doc.add_section(WD_SECTION.NEW_PAGE)
bd.page_height = Inches(11.69); bd.page_width = Inches(8.27)
bd.top_margin = Inches(1.0); bd.bottom_margin = Inches(1.0)
bd.left_margin = Inches(1.0); bd.right_margin = Inches(1.0)
bd.header_distance = Inches(0.5); bd.footer_distance = Inches(0.5)
page_border(bd)
heading_footer_body(doc, TITLE_CAPS, DEPT_FOOT)
set_page_numbering(bd, fmt='decimal', start=1)

# -------------------- CHAPTER 1
chapter_title(doc, "1", "INTRODUCTION", new_page=False)
body(doc, ("Modern supply chains make extensive use of technology, including cloud-computing platforms, Internet of "
           "Things (IoT) devices and large amounts of software. This increases efficiency throughout the supply chain "
           "by improving communication and collaboration between its members — suppliers, manufacturers, "
           "distributors and service providers. However, this same connectivity leaves supply chains open to cyber "
           "threats. Because today's supply chains depend heavily on external services, software networks and digital "
           "data, they face a high risk of attacks ranging from unauthorized access and unusual activity to data "
           "corruption, compromised trusted sources and malicious software, any of which can disrupt normal "
           "operation."))
body(doc, ("It is therefore essential to be able to identify threats quickly and accurately. Traditional security "
           "approaches can be quite inflexible and may miss new threats. Owing to manual investigation and a lack of "
           "integration, threats can take longer to be identified, and data can become siloed, making it difficult to "
           "maintain a single source of truth. Conventional tools may also be unable to detect unusual behaviour that "
           "does not match a known signature. Logs and alerts must be analysed manually, requiring considerable time "
           "and effort to spot suspicious activity, and without a standardized way of assessing risk it becomes hard "
           "to prioritize the most important incidents."))
body(doc, ("To address these limitations, this project builds a web application that provides cyber-security "
           "monitoring for a simulated software supply chain. Security-related events — covering packages, "
           "third-party dependencies, authentication and communication — are ingested, processed and analysed "
           "using Artificial Intelligence and Machine Learning to detect threats and anomalies, and each event is "
           "assigned a risk level based on its severity. The findings are presented through a central dashboard built "
           "using the Digital-Shadow concept, giving security analysts timely, consolidated visibility of the supply "
           "chain."))

section_heading(doc, "1.1 Existing System")
bullet(doc, ("Conventional security solutions tend to be inflexible and might fail to detect emerging threats. "
             "It may take longer to identify threats due to manual investigation and poor integration, and data can "
             "become siloed, making it hard to maintain a single source of truth."))
bullet(doc, ("Existing tools can also miss unusual behaviour that does not follow expected signatures. A large "
             "amount of manual effort is required to go through logs and alerts to identify potential suspicious "
             "activity, and in the absence of a standardized risk-assessment method it becomes difficult to "
             "prioritize the most significant incidents. These shortcomings highlight the need for a more adaptive, "
             "automated and integrated approach to supply-chain security."))

section_heading(doc, "1.2 Proposed System")
bullet(doc, ("The proposed system relies on Artificial Intelligence and Machine Learning techniques to analyse "
             "supply-chain data and identify suspicious activity. First, a data-preprocessing stage cleans the data "
             "and extracts relevant features. AI-based threat detection then classifies suspicious activity, while "
             "anomaly detection identifies irregularities that fall outside normal behaviour."))
bullet(doc, ("A risk-assessment module categorizes events according to their level of risk (Low, Medium or High) "
             "and raises alerts for high-severity incidents. The system also includes a central dashboard that "
             "visually presents monitoring information and threat analysis, together with event and result management "
             "backed by the system's storage. The prototype is implemented with a React (Vite) front end, a Python "
             "FastAPI back end, an event import service and a document store, and integrates XGBoost, Isolation "
             "Forest and rule-based detection for comprehensive coverage."))

section_heading(doc, "1.3 Motivation")
bullet(doc, ("The increasing use of digital technologies in supply chains has created cyber-security risks such as "
             "unauthorized access, malware, data manipulation and third-party attacks. Traditional rule-based and "
             "signature-based detection methods may fail to identify new or unknown threats, while manual monitoring "
             "of large volumes of security data can delay threat identification."))
bullet(doc, ("This project is therefore motivated by the need for timely security monitoring, better risk "
             "prioritization and improved visibility into supply-chain activities using Artificial Intelligence and "
             "Machine Learning. By combining automated detection with a consolidated dashboard, the system aims to "
             "reduce response times and help analysts focus on the incidents that matter most."))

section_heading(doc, "1.4 Objectives of the Work")
for o in [
    "To build an AI-driven supply-chain security system that combines data processing, threat analysis, risk "
    "assessment and dashboard visualization.",
    "To process supply-chain data and extract relevant features for threat prediction and anomaly detection.",
    "To implement and evaluate machine-learning models such as Neural Networks, XGBoost, Random Forest and "
    "Isolation Forest.",
    "To evaluate how well the models perform using suitable metrics such as accuracy, precision, recall and "
    "F1-score.",
    "To present detected threats, anomalies, risk levels and alerts through a single, easy-to-understand Security "
    "Operations dashboard.",
]:
    bullet(doc, o)

section_heading(doc, "1.5 Scope of the Project")
body(doc, ("The proposed system is designed as a web-based application suitable for monitoring software supply "
           "chains in organizations, development teams and security operations centres where visibility over "
           "dependencies, packages and build activity is essential. It integrates multiple detection techniques "
           "— supervised classification with XGBoost, unsupervised anomaly detection with Isolation Forest, and "
           "deterministic security rules — to analyse files, dependency manifests, Software Bill of Materials "
           "(SBOM) documents and simulated security events."))
body(doc, ("Because this is a prototype, the quality of the simulated events, the detection methods and the "
           "machine-learning models determines how effective the application is. The current scope covers ingestion "
           "and validation of events, feature extraction, threat classification, anomaly detection, risk scoring, "
           "alerting and reporting through a central dashboard. Validation against large-scale, real-world supply-"
           "chain data is identified as future work."))

section_heading(doc, "1.6 Organization of the Project Report")
for h, d in [
    ("Chapter 1 – Introduction",
     "introduces the problem of software supply-chain security, the limitations of traditional approaches, and the "
     "proposed AI-driven solution, along with the motivation, objectives, scope and overview of the report."),
    ("Chapter 2 – Literature Survey",
     "reviews existing research on supply-chain security, machine-learning based attack detection, digital-twin "
     "frameworks, early-warning systems and cyber-risk prediction, and identifies the research gap."),
    ("Chapter 3 – System Requirement and Specification",
     "describes the system analysis, functional and non-functional requirements, and the hardware, software, tools "
     "and technologies used to develop the application."),
    ("Chapter 4 – System Design",
     "explains the overall architecture, input/output design and object-oriented design through architecture, class, "
     "use-case, sequence, transition, activity and data-flow diagrams."),
    ("Chapter 5 – Implementation",
     "focuses on the implementation modules, including data collection, data processing, application architecture, "
     "dataset and database, model training, and evaluation."),
    ("Chapter 6 – System Testing",
     "discusses the testing methods used to verify correctness and reliability, including unit, integration and "
     "acceptance testing."),
    ("Chapter 7 – Results",
     "presents the project workflow, the outcome of the proposed system and screenshots of the implemented "
     "application."),
    ("Chapter 8 – Conclusion and Future Scope",
     "summarizes the work and key outcomes and suggests future improvements such as real-world datasets, threat "
     "intelligence and automation."),
]:
    runs_para(doc, [(h + ": ", dict(size=12, bold=True)), (d.capitalize() if False else d, dict(size=12))])

# -------------------- CHAPTER 2 LITERATURE SURVEY
chapter_title(doc, "2", "LITERATURE SURVEY")
body(doc, ("This literature review consists of research carried out into software supply-chain security, machine-"
           "learning based attack detection, digital-twin frameworks, early-warning systems and cyber-risk "
           "prediction. It provides an overview of how Artificial Intelligence and Machine Learning techniques can be "
           "used to detect and analyse potential threats within a supply chain, and establishes the foundation for "
           "the proposed system."))

lit = [
    ("2.1 Toqeer Ali Syed et al. (2025)",
     "Agentic AI for Autonomous Defense in Software Supply Chain Security: Beyond Provenance to Vulnerability "
     "Mitigation",
     "AI agents are discussed in terms of how they can be used to protect software supply chains. This relates to the "
     "project through the use of AI-assisted techniques to help assess the risks to supply-chain security.",
     "The paper does not provide detailed information on the AI architecture, datasets or experimentation, which "
     "limits reproducibility."),
    ("2.2 Asmau Oyinlade Olaniyi et al. (2025)",
     "Machine Learning Model for Detecting Attack in Service Supply Chain",
     "This study looks at using machine-learning techniques to identify attacks in service supply chains. It is "
     "relevant because data-driven techniques can be used to better classify suspicious activities within supply "
     "chains.",
     "Specific algorithms, datasets, types of threats and evaluation results are not clearly specified."),
    ("2.3 Matteo Gabellini et al. (2025)",
     "Conceptualization and Validation of an Intelligent Digital Twin Design Framework for Supply Chain Risk "
     "Management",
     "This research presents the design and validation of an Intelligent Digital Twin framework for managing supply-"
     "chain risk. Digital-twin methodologies can be applied to the supply-chain operational context to enable risk "
     "analysis, which influenced the Digital-Shadow dashboard in this project.",
     "No details on the detailed architecture or the validation outcomes are provided."),
    ("2.4 Sichong Huang (2025)",
     "AI-Driven Early Warning Systems for Supply Chain Risk Detection: A Machine Learning Approach",
     "This study considers how machine learning can be applied to create early-warning systems — an important "
     "field for spotting early indicators of threats. The project draws on this to link anomaly scoring, temporal "
     "event correlation and risk alerts.",
     "No details about the models, datasets or results are given."),
    ("2.5 Kevin Hu, Retsef Levi, Raphael Yahalom and El Ghali Zerhouni (2025)",
     "Supply Chain Characteristics as Predictors of Cyber Risk: A Machine-Learning Assessment",
     "This research shows how supply-chain and machine-learning features can be used to predict cyber risk. Using "
     "supply-chain features helps improve feature engineering to prioritize risk, which informed the feature set used "
     "in this project.",
     "The work focuses on prediction and does not integrate a real-time monitoring dashboard."),
    ("2.6 B. Srilatha and K. Vijaya Babu (2025)",
     "Real-Time Cyber Threat Prediction for Supply Chain Security: A Machine Learning-Based Framework",
     "This paper proposes a machine-learning framework for real-time cyber-threat prediction in supply chains, "
     "supporting the project's goal of timely detection and alerting.",
     "The framework is not validated on diverse, real-world supply-chain telemetry."),
    ("2.7 A. O. Al-Ansari and T. M. Alsubait (2022)",
     "Predicting Cyber Threats Using Machine Learning for Improving Cyber Supply Chain Security",
     "This study applies machine learning to predict cyber threats and improve supply-chain security, demonstrating "
     "the feasibility of predictive, data-driven defence.",
     "Applicability is limited to the specific dataset and threat types considered."),
]
for head, title, work, demerit in lit:
    runs_para(doc, [(head + " — ", dict(size=13, bold=True)), (title, dict(size=12, bold=True))],
              space_before=8, space_after=4)
    sub_heading(doc, "Work Carried Out:", space_before=2, space_after=2)
    body(doc, work, space_after=6)
    sub_heading(doc, "Observation / Limitation:", space_before=2, space_after=2)
    body(doc, demerit, space_after=4)

section_heading(doc, "2.8 Research Gap")
body(doc, ("This project builds on previous research into detecting attacks, anomalies and predicting risk in the "
           "supply chain with machine learning. Most existing studies address these aspects individually and are "
           "validated only on limited or synthetic data. The proposed system attempts to bring them together into a "
           "single solution that combines XGBoost classification, Isolation Forest anomaly detection, deterministic "
           "rules, temporal event correlation and risk scoring, all surfaced through a central Security Operations "
           "dashboard. Further testing with real supply-chain data is required to strengthen generalization."))

section_heading(doc, "2.9 Summary of Related Work")
body(doc, ("The literature review demonstrates how machine learning, anomaly detection and predictive analysis, "
           "together with explainability, can all contribute to securing the software supply chain. In this project "
           "these elements are combined using both supervised and unsupervised models, deterministic security rules, "
           "temporal event correlation, risk scoring and a central monitoring dashboard. Because the current system "
           "has been tested using synthetic telemetry, additional testing with real-world supply-chain data is "
           "needed to confirm its effectiveness."))

# -------------------- CHAPTER 3 SRS
chapter_title(doc, "3", "SYSTEM REQUIREMENT AND SPECIFICATION")
section_heading(doc, "3.1 System Analysis")
bullet(doc, ("This project is a web application that provides cyber-security monitoring within a simulated software "
             "supply chain. Security-related events — such as package security, third-party dependencies, "
             "authentication and communication — are used to detect potential malicious activity. These events "
             "are monitored and processed using AI to detect threats and anomalies, and each event is assigned a risk "
             "level based on its severity (Low, Medium or High)."))
bullet(doc, ("The web application includes a dashboard that uses the Digital-Shadow method to present results. The "
             "application uses React.js for the front end, Python FastAPI for the back end, PostgreSQL for storing "
             "information, WebSockets for real-time updates and JWT authentication with Role-Based Access Control "
             "(RBAC). As this is a prototype, the quality of the simulated events, the detection methods and the "
             "machine-learning models determines the overall quality of the application."))

section_heading(doc, "3.2 Functional Requirements")
body(doc, "The major functional requirements of the system are:", space_after=4)
for lead, rest in [
    ("User Authentication: ", "allows users to log in securely using JWT authentication."),
    ("Security Monitoring: ", "continuously monitors incoming security events from the supply chain."),
    ("Event Validation: ", "ensures events are valid and ready for further analysis."),
    ("AI Threat Detection: ", "uses machine-learning algorithms to identify and categorize suspicious activity."),
    ("Anomaly Detection: ", "identifies irregular behaviour that does not match normal patterns."),
    ("Risk Assessment: ", "assesses and scores the risk level of each event."),
    ("Alerting: ", "alerts users of any suspicious or high-risk activity."),
    ("Digital-Shadow Dashboard: ", "gives insight into identified events, threats, risks and raised alerts."),
    ("Event Management & Security: ", "ensures security-related information is stored and that only users with the "
     "correct permissions can access the application."),
]:
    bullet(doc, rest, bold_lead=lead)

section_heading(doc, "3.3 Non-Functional Requirements")
body(doc, "The major non-functional requirements are:", space_after=4)
for lead, rest in [
    ("Performance: ", "processing of security events quickly and efficiently."),
    ("Reliability: ", "the application processes legitimate events consistently and correctly handles invalid "
     "inputs."),
    ("Usability: ", "a clear dashboard is provided so users can identify event details, threat category and risk "
     "level."),
    ("Scalability: ", "the system is designed so that it can scale to handle additional events and users."),
    ("Maintainability: ", "components of the application are modular and can be independently maintained."),
    ("Security: ", "authentication and role-based access control protect sensitive security information."),
]:
    bullet(doc, rest, bold_lead=lead)

section_heading(doc, "3.4 Tools and Technologies Required")
sub_heading(doc, "3.4.1 Hardware Requirements")
hw = doc.add_table(rows=1, cols=2); hw.style = 'Table Grid'
for c, t in zip(hw.rows[0].cells, ["Component", "Requirement"]):
    run_font(c.paragraphs[0].add_run(t), 12, bold=True)
for comp, req in [("Processor", "Intel Core i5 or equivalent"),
                  ("RAM", "8 GB minimum, 16 GB recommended"),
                  ("Storage", "Sufficient space for project files and database (256 GB SSD recommended)"),
                  ("Graphics", "No dedicated GPU required for the prototype")]:
    cells = hw.add_row().cells
    run_font(cells[0].paragraphs[0].add_run(comp), 12)
    run_font(cells[1].paragraphs[0].add_run(req), 12)
cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_font(cap.add_run("Table 3.1: Hardware Requirements"), 11, bold=True)

sub_heading(doc, "3.4.2 Software Requirements")
sw = doc.add_table(rows=1, cols=2); sw.style = 'Table Grid'
for c, t in zip(sw.rows[0].cells, ["Software", "Technology / Tool"]):
    run_font(c.paragraphs[0].add_run(t), 12, bold=True)
for s, tt in [("Operating System", "Windows 10/11 or Linux"),
              ("Programming Languages", "Python, JavaScript"),
              ("Frontend", "React.js, Vite, HTML, CSS"),
              ("Backend", "Python FastAPI"),
              ("Database", "PostgreSQL / In-memory document store"),
              ("Machine Learning", "Scikit-learn, XGBoost"),
              ("Data Processing", "Pandas, NumPy"),
              ("Communication", "WebSockets"),
              ("Security", "JWT, RBAC")]:
    cells = sw.add_row().cells
    run_font(cells[0].paragraphs[0].add_run(s), 12)
    run_font(cells[1].paragraphs[0].add_run(tt), 12)
cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_font(cap.add_run("Table 3.2: Software Requirements"), 11, bold=True)

# -------------------- CHAPTER 4 SYSTEM DESIGN
chapter_title(doc, "4", "SYSTEM DESIGN")
section_heading(doc, "4.1 Overall System Architecture")
body(doc, ("The system design consists of multiple components, including the user interface, event monitoring, data "
           "processing, AI detection, risk assessment, alert generation, database handling and live communication. "
           "The user interacts with the application through the React front end. Security events are collected from "
           "the simulated environment and passed into data processing, which validates the data and extracts key "
           "features. The data is then passed to AI detection, where machine-learning and rule-based techniques are "
           "applied. Depending on the output of this component, the risk-assessment module decides on the threat "
           "level and produces alerts. All identified events and the associated security information are displayed on "
           "the dashboard."))
add_figure(doc, "image3.png", 6.0, "Fig. 4.1: Overall System Architecture")

section_heading(doc, "4.2 Input / Output Design")
body(doc, ("Security details are captured from the simulated supply chain, such as security events, event timestamps, "
           "event categories, package details, dependency details and authentication activities. These inputs are "
           "validated and transformed into features for analysis."))
body(doc, ("Outputs are provided to aid in detecting and analysing suspicious activity. They include detected "
           "anomalies, threat classifications, threat risk levels and alerts. These outputs are displayed within the "
           "dashboard, giving the analyst a consolidated view of the supply chain's security posture."))
add_figure(doc, "image4.png", 6.0, "Fig. 4.2: Input / Output Design")

section_heading(doc, "4.3 Object-Oriented Design")
body(doc, ("The object-oriented design uses classes and the relationships between them to represent the system. This "
           "helps organise the application's various components and describe how they interact with each other. The "
           "key design diagrams are presented below."))
sub_heading(doc, "4.3.1 Class Diagram")
body(doc, ("The class diagram outlines the core system classes along with their key attributes, functions and the "
           "connections between them within the supply-chain security platform."), space_after=4)
add_figure(doc, "image5.png", 5.6, "Fig. 4.3: Class Diagram")
sub_heading(doc, "4.3.2 Use Case Diagram")
body(doc, ("The use-case diagram represents the primary operations in which the user interacts with the system "
           "— logging in, monitoring events, requesting threat analysis and viewing alerts and reports."),
     space_after=4)
add_figure(doc, "image6.png", 5.6, "Fig. 4.4: Use Case Diagram")
sub_heading(doc, "4.3.3 Sequence Diagram")
body(doc, ("The sequence diagram shows the order of interactions between the user, the UI, the data preprocessor, the "
           "ML predictor and the database during authentication, event submission, detection and result display."),
     space_after=4)
add_figure(doc, "image7.png", 6.0, "Fig. 4.5: Sequence Diagram")
sub_heading(doc, "4.3.4 Transition Diagram")
body(doc, "The transition diagram shows the state transitions within the system as an event is processed.",
     space_after=4)
add_figure(doc, "image8.jpeg", 6.0, "Fig. 4.6: Transition Diagram")
sub_heading(doc, "4.3.5 Activity Diagram")
body(doc, ("The activity diagram describes the flow of activities from user login and event input through validation, "
           "feature extraction, detection, risk scoring and result display."), space_after=4)
add_figure(doc, "image9.jpeg", 4.6, "Fig. 4.7: Activity Diagram")
sub_heading(doc, "4.3.6 Data Flow Diagram")
body(doc, ("The data-flow diagram represents how data moves through the system, from event sources and preprocessing "
           "to detection, risk assessment, storage and visualization."), space_after=4)
add_figure(doc, "image10.jpeg", 6.0, "Fig. 4.8: Data Flow Diagram")

section_heading(doc, "4.4 Algorithm")
body(doc, ("The detection pipeline combines supervised and unsupervised learning with deterministic rules. XGBoost is "
           "used to classify the type of threat, an Isolation Forest flags anomalous events, and rule-based checks "
           "add security context. The mathematical expressions governing feature scaling, anomaly scoring and risk "
           "computation are summarized below."), space_after=4)
add_figure(doc, "image11.png", 5.6, "Fig. 4.9: Mathematical Expressions")

# -------------------- CHAPTER 5 IMPLEMENTATION
chapter_title(doc, "5", "IMPLEMENTATION")
section_heading(doc, "5.1 Modules")
body(doc, "The system is divided into the following modules:", space_after=4)
for m in ["Data Collection", "Data Processing", "Application Architecture Design", "Dataset and Database",
          "Model Training", "Evaluation and Metrics", "Functions / Coding"]:
    bullet(doc, m)

section_heading(doc, "5.2 Module Description")
sub_heading(doc, "5.2.1 Data Collection")
body(doc, ("The Data Collection module gathers software supply-chain data for analysis. It supports dependency files "
           "such as requirements.txt and package.json, SBOM files in CycloneDX and SPDX formats, CSV datasets, "
           "supported ZIP archives and simulated security events. The collected information helps identify vulnerable "
           "dependencies, suspicious package changes, authentication anomalies and possible supply-chain attacks."))
sub_heading(doc, "5.2.2 Data Processing")
body(doc, ("The Data Processing module validates and prepares the collected data for analysis. It extracts relevant "
           "features such as version changes, authentication attempts, failed logins, API request rates, external "
           "network connections, CVSS scores, file changes, package download counts, checksum status and maintainer "
           "verification. These features are used by the detection and risk-assessment modules."))
sub_heading(doc, "5.2.3 Application Architecture Design")
body(doc, ("The application follows a modular web architecture with React on the front end and FastAPI on the back "
           "end. The React front end is responsible for displaying the dashboard, file upload, security alerts and "
           "monitoring tools. The FastAPI back end is responsible for file analysis, API calls, machine-learning "
           "inference and storing the data."))
add_figure(doc, "image3.png", 5.8, "Fig. 5.1: Application Architecture")
sub_heading(doc, "5.2.4 Dataset and Database")
body(doc, ("The project was carried out on a dataset of 6,000 samples, split into 4,800 training samples and 1,200 "
           "test samples. This dataset contained various types of activity, including benign events, typosquatting, "
           "dependency hijacking, credential abuse and API exfiltration. Within the system, tables store information "
           "about packages, analysis results, security threats, alerts, anomalies, model predictions, logs and "
           "analyst feedback."))
ds = doc.add_table(rows=1, cols=2); ds.style = 'Table Grid'
for c, t in zip(ds.rows[0].cells, ["Dataset Property", "Value"]):
    run_font(c.paragraphs[0].add_run(t), 12, bold=True)
for k, v in [("Total samples", "6,000"), ("Training samples", "4,800"), ("Test samples", "1,200"),
             ("Classes", "Benign, Typosquatting, Dependency Hijacking, Credential Abuse, API Exfiltration")]:
    cells = ds.add_row().cells
    run_font(cells[0].paragraphs[0].add_run(k), 12)
    run_font(cells[1].paragraphs[0].add_run(v), 12)
cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_font(cap.add_run("Table 5.1: Dataset Composition"), 11, bold=True)
sub_heading(doc, "5.2.5 Model Training")
body(doc, ("This system uses a supervised machine-learning algorithm to classify potential threats within the supply "
           "chain. XGBoost is employed to classify threats, an Isolation Forest algorithm is applied to identify "
           "anomalies, and a Random Forest algorithm serves as a point of comparison. The model predictions are then "
           "used alongside rule-based detection and other security indicators to reach a final decision."))
sub_heading(doc, "5.2.6 Evaluation and Metrics")
body(doc, ("Evaluation is performed on the machine-learning models using Accuracy, Precision, Recall and F1-Score. "
           "The Isolation Forest results are used to find anomalous activity. Together, these metrics show how well "
           "the threat-detection system is working and whether it produces an acceptable number of false positives."))

# -------------------- CHAPTER 6 SYSTEM TESTING
chapter_title(doc, "6", "SYSTEM TESTING")
section_heading(doc, "6.1 Testing")
body(doc, ("System testing verifies the correctness and reliability of the application by checking that each "
           "component behaves as expected and that the components work correctly together. Test cases were designed "
           "to validate event ingestion, feature extraction, threat classification, anomaly detection, risk scoring "
           "and the dashboard, using both legitimate and malformed inputs."))
section_heading(doc, "6.2 Unit Testing")
body(doc, ("Unit testing checks individual functions and modules in isolation. The data-processing functions were "
           "tested with valid and invalid events to confirm that features are extracted correctly and that invalid "
           "inputs are rejected. The detection functions were tested with known benign and malicious samples to "
           "confirm that XGBoost returns the expected threat category and that the Isolation Forest flags anomalous "
           "records."))
section_heading(doc, "6.3 Integration Testing")
body(doc, ("Integration testing verifies that the front end, back end, detection engine and database work together "
           "correctly. End-to-end flows were exercised — a user logs in, an event is ingested, the back end "
           "processes and classifies it, a risk level is assigned, an alert is raised when appropriate, and the "
           "result appears on the dashboard in real time through the WebSocket connection."))
section_heading(doc, "6.4 Acceptance Testing")
body(doc, ("Acceptance testing confirms that the system meets its functional and usability requirements from the "
           "user's perspective. During a prototype run, 20 simulated events were ingested; all 20 were accepted and "
           "0 were rejected, and the resulting threats, risk levels and alerts were displayed correctly on the "
           "dashboard, confirming that the end-to-end workflow performs as intended."))

# -------------------- CHAPTER 7 RESULTS
chapter_title(doc, "7", "RESULTS")
section_heading(doc, "7.1 Project Workflow")
body(doc, ("The process flow shows the operation of the proposed system. First, the user is authenticated and given "
           "access to the security dashboard. The system then either analyses the supported files or simulates inputs "
           "from events. The data is processed and analysed using XGBoost, Isolation Forest and rule-based detection. "
           "This generates results that are used to evaluate risk, and the identified information is finally displayed "
           "via the dashboard."))
add_figure(doc, "image12.jpeg", 6.0, "Fig. 7.1: Project Workflow Diagram")

section_heading(doc, "7.2 Outcome of the Proposed Project")
body(doc, ("This project demonstrates a complete solution for monitoring a software supply chain using machine "
           "learning, rule-based detection, correlation and risk analysis. It can analyse files, dependencies, SBOMs "
           "and security events and manage alerts through a central dashboard. During the Executive Software Supply "
           "Chain Security Report run, nine telemetry events were logged, three critical security incidents and five "
           "high-risk threats were identified, and eleven packages were monitored. The prototype successfully ingested "
           "20 simulated events, of which 20 were accepted and 0 were rejected."))
body(doc, ("Overall, the project provides a solid base for detecting suspicious behaviour and displaying security "
           "results. Further testing with real supply-chain data would strengthen the evaluation and confirm the "
           "system's effectiveness in production environments."))

section_heading(doc, "7.3 Screenshots")
shots = [
    ("image13.png", "Fig. 7.2: Login Page"),
    ("image14.png", "Fig. 7.3: Security Monitoring Dashboard"),
    ("image15.png", "Fig. 7.4: Dependency Security Analysis"),
    ("image16.png", "Fig. 7.5: SBOM Explorer"),
    ("image17.png", "Fig. 7.6: Real-Time Security Monitoring & Event Ingestion Stream"),
    ("image18.png", "Fig. 7.7: Security Alerts and Incident Management"),
    ("image19.png", "Fig. 7.8: Threat Intelligence and XGBoost Threat Classification"),
    ("image20.png", "Fig. 7.9: Executive Software Supply Chain Security Report"),
]
for img, capn in shots:
    add_figure(doc, img, 6.0, capn)

# -------------------- CHAPTER 8 CONCLUSION
chapter_title(doc, "8", "CONCLUSION AND FUTURE SCOPE")
section_heading(doc, "8.1 Conclusion")
body(doc, ("The project, “%s,” presents an AI-based approach to monitoring and identifying potential "
           "cyber-security threats in software supply chains. It combines several techniques — XGBoost "
           "classification, Isolation Forest anomaly detection and rule-based risk assessment — to enable threat "
           "detection and risk scoring." % TITLE))
body(doc, ("The application includes several features that enable the user to review the security of files and "
           "directories, dependencies and SBOMs, view events, receive alerts about incidents and provide reports to "
           "executives, all through a single dashboard. This supports reporting on security findings and the "
           "investigation of suspicious events. The project has shown how Artificial Intelligence techniques can be "
           "used alongside security monitoring to help secure the supply chain. The success of the system depends on "
           "the quality of the data provided, the models' performance and validation using real supply-chain data."))
section_heading(doc, "8.2 Future Scope")
for lead, rest in [
    ("Real-World Datasets: ", "the system could be tested with larger and more realistic datasets to provide a "
     "realistic insight into how effective it is at detecting threats."),
    ("Threat Intelligence: ", "future versions could be expanded with external threat-intelligence and vulnerability "
     "feeds, allowing the system to use up-to-date information about known vulnerabilities and new threats."),
    ("Automation: ", "tools could be added to provide a level of automation, reducing manual intervention when "
     "dealing with suspicious activity and high-risk threats."),
    ("Improved Monitoring: ", "the system could use more sources, including various software repositories, package "
     "managers and development environments, to give a better overview of security activity."),
    ("Improved Dashboard & Reports: ", "additional visualization, summarization and reporting features could help "
     "users better understand detected threats and the associated risk and security posture."),
]:
    bullet(doc, rest, bold_lead=lead)

# -------------------- REFERENCES
chapter_title(doc, "", "REFERENCES")
refs = [
    "T. A. Syed, M. R. Belgaum, S. Jan, A. A. Khan, and S. S. Alqahtani, “Agentic AI for Autonomous Defense in "
    "Software Supply Chain Security: Beyond Provenance to Vulnerability Mitigation,” in Proc. 2025 Int. Conf. on "
    "Computer and Applications (ICCA), 2025, doi: 10.1109/ICCA66035.2025.11430751.",
    "A. O. Olaniyi, O. A. Ayeni, and M. G. Adewunmi, “Machine Learning Model for Detecting Attack in Service "
    "Supply Chain,” Journal of Information Security and Cybercrimes Research, vol. 8, no. 1, pp. 1–16, 2025, "
    "doi: 10.26735/GNVR4188.",
    "M. Gabellini, A. Regattieri, M. Bortolini, and M. Ronchi, “Conceptualization and Validation of an "
    "Intelligent Digital Twin Design Framework for Supply Chain Risk Management,” Int. J. of Information "
    "Management Data Insights, vol. 5, no. 2, art. 100365, 2025, doi: 10.1016/j.jjimei.2025.100365.",
    "S. Huang, “AI-Driven Early Warning Systems for Supply Chain Risk Detection: A Machine Learning "
    "Approach,” Academic Journal of Computing & Information Science, vol. 8, no. 9, pp. 92–107, 2025, doi: "
    "10.25236/AJCIS.2025.080913.",
    "K. Hu, R. Levi, R. Yahalom, and E. G. Zerhouni, “Supply Chain Characteristics as Predictors of Cyber Risk: "
    "A Machine-Learning Assessment,” IEEE Trans. on Dependable and Secure Computing, vol. 22, no. 5, pp. "
    "5648–5657, 2025, doi: 10.1109/TDSC.2025.3571045.",
    "B. Srilatha and K. Vijaya Babu, “Real-Time Cyber Threat Prediction for Supply Chain Security: A Machine "
    "Learning-Based Framework,” in Proc. 10th Int. Conf. on Research in Intelligent Computing in Engineering "
    "(RICE), 2025, doi: 10.1109/RICE67503.2025.11439960.",
    "P. Ananthi, N. D. Kathamuthu, D. Gopinath, and C. Karthikeyan, “Enhancing Cybersecurity in the Supply Chain "
    "through Predictive Analytics for Cyber Threats,” in Proc. 2nd Int. Conf. on Artificial Intelligence and "
    "Machine Learning Applications (AIMLA), 2024, doi: 10.1109/AIMLA59606.2024.10531400.",
    "T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” in Proc. 22nd ACM SIGKDD Int. "
    "Conf. on Knowledge Discovery and Data Mining, pp. 785–794, 2016, doi: 10.1145/2939672.2939785.",
    "F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation Forest,” in Proc. 8th IEEE Int. Conf. on Data Mining, "
    "pp. 413–422, 2008, doi: 10.1109/ICDM.2008.17.",
    "B. M. Reichert and R. R. Obelheiro, “Software Supply Chain Security: A Systematic Literature Review,” "
    "Int. J. of Computers and Applications, vol. 46, no. 10, pp. 853–867, 2024, doi: "
    "10.1080/1206212X.2024.2390978.",
    "M. Ohm, H. Plate, A. Sykosch, and M. Meier, “Backstabber’s Knife Collection: A Review of Open Source "
    "Software Supply Chain Attacks,” in Proc. Int. Symp. on Research in Attacks, Intrusions and Defenses (RAID), "
    "2020, arXiv:2005.09535.",
    "M. Zimmermann, C.-A. Staicu, C. Tenny, and M. Pradel, “Small World with High Risks: A Study of Security "
    "Threats in the npm Ecosystem,” in Proc. 28th USENIX Security Symp., pp. 995–1010, 2019.",
    "A. Ladisa, H. Plate, M. Martinez, and O. Barais, “SoK: Taxonomy of Attacks on Open-Source Software Supply "
    "Chains,” in Proc. 2023 IEEE Symp. on Security and Privacy, 2023, doi: 10.1109/SP46215.2023.10179304.",
    "M. Souppaya, K. Scarfone, and D. Dodson, “Secure Software Development Framework (SSDF) Version 1.1,” "
    "NIST Special Publication 800-218, 2022, doi: 10.6028/NIST.SP.800-218.",
    "National Telecommunications and Information Administration, “The Minimum Elements for a Software Bill of "
    "Materials (SBOM),” U.S. Department of Commerce, 2021.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.35)
    run_font(p.add_run("[%d] " % i), 12, bold=True)
    run_font(p.add_run(r), 12)

doc.save(os.path.join(os.path.dirname(__file__), "Final_Report.docx"))
print("Final_Report.docx saved")
