# -*- coding: utf-8 -*-
import os
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
import vtu
from vtu import (new_document, body, bullet, section_heading, sub_heading,
                 add_figure, run_font, page_border, set_page_numbering,
                 page_number_field, heading_footer_body)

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


# ===================== TITLE PAGE
center("VISVESVARAYA TECHNOLOGICAL UNIVERSITY", 15, bold=True, color=(0x8B, 0, 0), before=6)
center("“Jnana Sangama”, Belagavi – 590018", 12, after=8)
img_center("image1.jpeg", 1.1)
center("A SYNOPSIS REPORT ON", 12, before=8, after=6)
center("“%s”" % TITLE, 13, bold=True, after=10)
center("Submitted By", 12, after=4)
t = doc.add_table(rows=0, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
for name, usn in TEAM:
    row = t.add_row().cells
    run_font(row[0].paragraphs[0].add_run(name), 12, bold=True)
    run_font(row[1].paragraphs[0].add_run("(%s)" % usn), 12, bold=True)
for c in t.columns[0].cells: c.width = Inches(3.0)
for c in t.columns[1].cells: c.width = Inches(1.6)
center("Under the guidance of", 12, before=10, after=4)
center("Dr. Athulya M S", 13, bold=True, color=(0x2E, 0x6B, 0x3E), after=2)
center("Associate Professor, Dept. of CSE – Cyber Security", 12, after=6)
img_center("image2.jpeg", 1.0)
center("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING – CYBER SECURITY", 12,
       bold=True, color=(0x1F, 0x4E, 0x79), before=8, after=2)
center("Dr. ACS COLLEGE OF ENGINEERING", 13, bold=True, color=(0x8B, 0, 0), after=2)
center("MYSORE ROAD, BANGALORE-560074", 11, color=(0x8B, 0, 0), after=2)
center("(2026-27)", 12)

# ===================== CERTIFICATE
doc.add_page_break()
center("Dr. ACS COLLEGE OF ENGINEERING", 15, bold=True, before=6, after=2)
center("DEPARTMENT OF CSE – CYBER SECURITY", 13, bold=True, after=10)
center("CERTIFICATE", 16, bold=True, after=12)
names_str = ", ".join("%s (%s)" % (n.title(), u) for n, u in TEAM)
body(doc, ("This is to certify that the project synopsis entitled “%s” submitted by %s to Visvesvaraya "
           "Technological University, Belagavi, as partial fulfillment of the requirements for the conferral of the "
           "degree of Bachelor of Engineering in CSE – Cyber Security, is a record of project work carried out "
           "by them under the supervision of the undersigned." % (TITLE, names_str)))
body(doc, ("This report, in whole or in part, has not been submitted to any other institution or university in "
           "pursuit of a degree."))
doc.add_paragraph().paragraph_format.space_after = Pt(28)
sig = doc.add_table(rows=2, cols=2)
run_font(sig.cell(0, 0).paragraphs[0].add_run("Dr. Athulya M S"), 12, bold=True)
run_font(sig.cell(1, 0).paragraphs[0].add_run("Associate Professor, CSE – Cyber Security"), 11)
pr = sig.cell(0, 1).paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run_font(pr.add_run("Dr. Nazneen Taj"), 12, bold=True)
pr2 = sig.cell(1, 1).paragraphs[0]; pr2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run_font(pr2.add_run("Associate Professor & HOD, CSE – Cyber Security"), 11)

# ===================== DECLARATION
doc.add_page_break()
center("DECLARATION", 16, bold=True, after=14)
we = ", ".join("%s (%s)" % (n.title(), u) for n, u in TEAM)
body(doc, ("We, %s, hereby declare that the project synopsis entitled “%s” is a record of work carried out "
           "by us under the supervision of Dr. Athulya M S, Associate Professor, Department of CSE – Cyber "
           "Security, Dr. ACS College of Engineering, Bangalore. This work has not formed the basis for the award of "
           "any other degree in this or any other institution or university. Sources used in preparing this synopsis "
           "are acknowledged in the references." % (we, TITLE)))
doc.add_paragraph().paragraph_format.space_after = Pt(24)
body(doc, "Signature of the student(s):", space_after=8)
dt = doc.add_table(rows=0, cols=2)
for i, (name, usn) in enumerate(TEAM, 1):
    row = dt.add_row().cells
    run_font(row[0].paragraphs[0].add_run("%d. %s" % (i, name)), 12)
    run_font(row[1].paragraphs[0].add_run(usn), 12)
for c in dt.columns[0].cells: c.width = Inches(3.2)
for c in dt.columns[1].cells: c.width = Inches(1.6)

# ===================== ABSTRACT + ACK
doc.add_page_break()
center("ABSTRACT", 16, bold=True, after=12)
body(doc, ("Modern digital supply chains often include software libraries, third-party services, tools, cloud "
           "infrastructure and other integrated systems. Although this can improve efficiency, it also creates "
           "several potential security risks, such as insecure dependencies, malicious packages, harmful updates and "
           "insecure integrations."))
body(doc, ("This project investigates approaches to proactively securing supply chains by leveraging AI, machine "
           "learning, event analysis and threat monitoring. This is achieved through the creation of a prototype "
           "consisting of a front end developed in React using Vite, a back end developed in Python using FastAPI, an "
           "event import service to simulate events, and an in-memory document store."))
body(doc, "Keywords: Supply Chain Security, Artificial Intelligence, Machine Learning, Threat Detection, FastAPI, "
          "React.js, Cybersecurity.", italic=True)
doc.add_paragraph().paragraph_format.space_after = Pt(6)
center("ACKNOWLEDGEMENT", 16, bold=True, after=10, before=6)
body(doc, ("We wish to express our gratitude to Visvesvaraya Technological University, Belagavi, and Dr. ACS College "
           "of Engineering, Bengaluru, for giving us an opportunity to complete this project as a part of our "
           "Bachelor of Engineering curriculum during the academic year 2026-27. We thank Dr. A C Shanmugam "
           "(Chairman) and Dr. Shylaja B S (Principal) for providing the necessary facilities and encouragement. We "
           "express our gratitude to Dr. Nazneen Taj (Associate Professor & Head of Department), CSE – Cyber "
           "Security, and to our guide Dr. Athulya M S (Associate Professor) for their valuable guidance and constant "
           "support. Finally, we thank all the teaching and non-teaching staff of the Department of CSE – Cyber "
           "Security and our team members for their cooperation."))

# ===================== BODY SECTION (arabic + header/footer)
bd = doc.add_section(WD_SECTION.NEW_PAGE)
bd.page_height = Inches(11.69); bd.page_width = Inches(8.27)
bd.top_margin = Inches(1.0); bd.bottom_margin = Inches(1.0)
bd.left_margin = Inches(1.0); bd.right_margin = Inches(1.0)
bd.header_distance = Inches(0.5); bd.footer_distance = Inches(0.5)
page_border(bd)
heading_footer_body(doc, TITLE_CAPS, DEPT_FOOT)
set_page_numbering(bd, fmt='decimal', start=1)

# ---- 1 Introduction
section_heading(doc, "1. Introduction", size=15, space_before=0)
body(doc, ("Modern supply chains make extensive use of technology, including cloud computing, IoT devices and "
           "software, which improves communication and collaboration between suppliers, manufacturers, distributors "
           "and service providers. However, this dependence on external services, software networks and digital data "
           "creates a high risk of cyber threats such as unauthorized access, unusual activity, data corruption and "
           "malicious software. Traditional security can be inflexible, relies on manual investigation of logs, and "
           "may miss new threats, making it difficult to prioritize the most important incidents."))
sub_heading(doc, "1.1 Existing System")
body(doc, ("Conventional security solutions tend to be inflexible and may fail to detect emerging threats. Manual "
           "investigation and poor integration delay detection, data can become siloed, and unusual behaviour that "
           "does not follow expected signatures can be missed. Without a standardized risk-assessment method it is "
           "difficult to prioritize significant incidents."))
sub_heading(doc, "1.2 Proposed System")
body(doc, ("The proposed system relies on Artificial Intelligence and Machine Learning to analyse supply-chain data "
           "and identify suspicious activity. Data preprocessing extracts relevant features; AI-based threat "
           "detection classifies suspicious activity; anomaly detection identifies irregularities; and a risk-"
           "assessment module categorizes events by risk level. A central dashboard presents monitoring information, "
           "threat analysis, event and result management."))
sub_heading(doc, "1.3 Motivation")
body(doc, ("The growing use of digital technologies in supply chains has created risks such as unauthorized access, "
           "malware, data manipulation and third-party attacks. Traditional rule-based and signature-based methods "
           "may miss new threats, while manual monitoring delays identification. This project is motivated by the "
           "need for timely monitoring, better risk prioritization and improved visibility using AI and ML."))
sub_heading(doc, "1.4 Objectives of the Work")
for o in ["To build an AI-driven supply-chain security system combining data processing, threat analysis, risk "
          "assessment and dashboard visualization.",
          "To process supply-chain data and extract relevant features for threat prediction and anomaly detection.",
          "To implement and evaluate ML models such as Neural Networks, XGBoost, Random Forest and Isolation Forest.",
          "To evaluate performance using accuracy, precision, recall and F1-score."]:
    bullet(doc, o)

# ---- 2 Literature Survey
section_heading(doc, "2. Literature Survey", size=15)
body(doc, ("Research into software supply-chain security, machine-learning based attack detection, digital-twin "
           "frameworks, early-warning systems and cyber-risk prediction shows that AI and ML can effectively detect "
           "and analyse threats. Studies by Syed et al. (2025), Olaniyi et al. (2025), Gabellini et al. (2025), Huang "
           "(2025) and Hu et al. (2025) demonstrate agentic AI defence, ML-based attack detection, intelligent "
           "digital-twin risk frameworks, early-warning systems and supply-chain features as predictors of cyber "
           "risk. Most address these aspects individually and are validated only on limited or synthetic data, which "
           "defines the research gap this project addresses by combining XGBoost, Isolation Forest, deterministic "
           "rules, temporal correlation and risk scoring in a single dashboard."))

# ---- 3 Requirements
section_heading(doc, "3. System Requirements and Specification", size=15)
body(doc, ("The system is a web application providing cyber-security monitoring within a simulated software supply "
           "chain. It uses React.js (front end), Python FastAPI (back end), PostgreSQL (storage), WebSockets (real-"
           "time updates) and JWT authentication with RBAC. Functional requirements include user authentication, "
           "security monitoring, event validation, AI threat detection, anomaly detection, risk assessment, alerting "
           "and a Digital-Shadow dashboard. Non-functional requirements include performance, reliability, usability, "
           "scalability, maintainability and security. The prototype runs on an Intel Core i5 (or equivalent) system "
           "with 8–16 GB RAM, using Python, JavaScript, Scikit-learn, XGBoost, Pandas and NumPy."))

# ---- 4 System Design
section_heading(doc, "4. System Design", size=15)
body(doc, ("The system consists of a user interface, event monitoring, data processing, AI detection, risk "
           "assessment, alert generation, database handling and live communication. Security events are collected "
           "from the simulated environment, validated, and processed to extract features; machine-learning and rule-"
           "based techniques then detect threats, the risk-assessment module assigns a threat level and produces "
           "alerts, and all findings are displayed on the dashboard."))
add_figure(doc, "image3.png", 5.8, "Fig. 4.1: Overall System Architecture")

# ---- 5 Implementation
section_heading(doc, "5. Implementation", size=15)
body(doc, ("The system is divided into modules for data collection, data processing, application architecture, "
           "dataset and database, model training, and evaluation. Data collection supports dependency files "
           "(requirements.txt, package.json), SBOMs (CycloneDX, SPDX), CSV datasets, ZIP archives and simulated "
           "events. Data processing extracts features such as version changes, failed logins, API request rates, "
           "CVSS scores and checksum status. The project used a dataset of 6,000 samples (4,800 training, 1,200 "
           "test) covering benign, typosquatting, dependency-hijacking, credential-abuse and API-exfiltration "
           "activity. XGBoost classifies threats, Isolation Forest detects anomalies, and Random Forest serves as a "
           "comparison, evaluated using accuracy, precision, recall and F1-score."))

# ---- 6 Results
section_heading(doc, "6. Results", size=15)
body(doc, ("The workflow authenticates the user, ingests files or simulated events, processes and analyses the data "
           "using XGBoost, Isolation Forest and rule-based detection, evaluates risk, and displays the results on the "
           "dashboard. During the Executive Software Supply Chain Security Report run, nine telemetry events were "
           "logged, three critical incidents and five high-risk threats were identified, and eleven packages were "
           "monitored. The prototype successfully ingested 20 simulated events (20 accepted, 0 rejected), "
           "demonstrating a working base for detecting suspicious behaviour and displaying security results."))
add_figure(doc, "image12.jpeg", 5.6, "Fig. 6.1: Project Workflow Diagram")

# ---- 7 Conclusion
section_heading(doc, "7. Conclusion", size=15)
body(doc, ("The project presents an AI-based approach to monitoring and identifying cyber-security threats in "
           "software supply chains by combining XGBoost classification, Isolation Forest anomaly detection and rule-"
           "based risk assessment within a single dashboard. It allows users to review the security of files, "
           "dependencies and SBOMs, view events, receive alerts and generate executive reports. Future work includes "
           "validation with real-world datasets, integration of external threat intelligence, automation and richer "
           "dashboards and reports."))

# ---- 8 References
section_heading(doc, "8. References", size=15)
refs = [
    "T. A. Syed et al., “Agentic AI for Autonomous Defense in Software Supply Chain Security,” in Proc. ICCA, "
    "2025, doi: 10.1109/ICCA66035.2025.11430751.",
    "A. O. Olaniyi et al., “Machine Learning Model for Detecting Attack in Service Supply Chain,” J. Inf. "
    "Security and Cybercrimes Research, vol. 8, no. 1, pp. 1–16, 2025.",
    "M. Gabellini et al., “An Intelligent Digital Twin Design Framework for Supply Chain Risk Management,” "
    "Int. J. Information Management Data Insights, vol. 5, no. 2, 2025.",
    "S. Huang, “AI-Driven Early Warning Systems for Supply Chain Risk Detection,” Academic J. Computing & "
    "Information Science, vol. 8, no. 9, pp. 92–107, 2025.",
    "T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” in Proc. ACM SIGKDD, pp. "
    "785–794, 2016.",
    "F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation Forest,” in Proc. IEEE ICDM, pp. 413–422, 2008.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.35)
    run_font(p.add_run("[%d] " % i), 12, bold=True)
    run_font(p.add_run(r), 12)

doc.save(os.path.join(os.path.dirname(__file__), "Synopsis.docx"))
print("Synopsis.docx saved")
