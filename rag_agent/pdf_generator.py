from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

import re


def format_llm_text(line: str):
    """
    Convert markdown-like syntax from the LLM into
    ReportLab-compatible HTML formatting.
    """

    # Convert **bold** → <b>bold</b>
    line = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", line)

    # Headings
    if line.startswith("###"):
        text = line.replace("###", "").strip()
        return f"<b><font size=16>{text}</font></b>"

    if line.startswith("##"):
        text = line.replace("##", "").strip()
        return f"<b><font size=14>{text}</font></b>"

    if line.startswith("#"):
        text = line.replace("#", "").strip()
        return f"<b><font size=18>{text}</font></b>"

    return line


def generate_bordered_pdf(report_text: str, output_path: str = "federated_round_report.pdf"):
    """
    Generates a clean multi-page PDF with:
    - page borders
    - proper formatting for headings and bold text
    - safe handling of long reports
    """

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=50,
        bottomMargin=50
    )

    elements = []

    styles = getSampleStyleSheet()

    body_style = ParagraphStyle(
        'BodyStyle',
        parent=styles['Normal'],
        fontSize=11,
        leading=15,
        spaceAfter=6
    )

    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontSize=18,
        alignment=1,
        spaceAfter=20
    )

    section_style = ParagraphStyle(
        'SectionStyle',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=10
    )

    # Convert text into formatted paragraphs
    for line in report_text.split("\n"):

        if line.strip() == "":
            elements.append(Spacer(1, 0.2 * inch))
            continue

        safe_line = line.replace("&", "&amp;")

        formatted_line = format_llm_text(safe_line)

        # Detect title
        if "Federated Training Progress Summary" in line:
            elements.append(Paragraph(formatted_line, title_style))

        # Detect numbered section headers
        elif re.match(r"^\d+\.", line.strip()):
            elements.append(Paragraph(f"<b>{formatted_line}</b>", section_style))

        else:
            elements.append(Paragraph(formatted_line, body_style))

    # Border drawing function
    def draw_page_border(canvas, doc):
        width, height = A4
        margin = 25

        canvas.saveState()
        canvas.setStrokeColor(colors.black)
        canvas.setLineWidth(1.2)

        canvas.rect(
            margin,
            margin,
            width - 2 * margin,
            height - 2 * margin
        )

        canvas.restoreState()

    doc.build(
        elements,
        onFirstPage=draw_page_border,
        onLaterPages=draw_page_border
    )

    return output_path