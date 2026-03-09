"""
Reporter — Generates downloadable PDF reports
using ReportLab library
"""
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from loguru import logger


def generate_pdf_report(
    query: str,
    answer: str,
    tools_used: list[str],
    sources: list[str],
    agent_reasoning: str,
    retrieval_score: float,
    response_time: float,
    model_used: str
) -> str:
    """
    Generate a professional PDF report.
    Returns the file path of the generated PDF.
    """

    # ── Setup output path ──────────────────────────────────────
    os.makedirs("reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"reports/RAG_Report_{timestamp}.pdf"

    # ── Setup document ─────────────────────────────────────────
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch
    )

    # ── Styles ─────────────────────────────────────────────────
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#1a3a5c"),
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold"
    )

    subtitle_style = ParagraphStyle(
        "CustomSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=20,
        alignment=TA_CENTER
    )

    section_header_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading1"],
        fontSize=13,
        textColor=colors.HexColor("#1a3a5c"),
        spaceBefore=16,
        spaceAfter=8,
        fontName="Helvetica-Bold",
        borderPad=4
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#2d3748"),
        spaceAfter=8,
        leading=16,
        alignment=TA_JUSTIFY
    )

    meta_style = ParagraphStyle(
        "MetaStyle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#718096"),
        spaceAfter=4
    )

    # ── Build content ──────────────────────────────────────────
    content = []

    # Title
    content.append(Paragraph("Enterprise RAG Intelligence Report", title_style))
    content.append(Paragraph(
        f"Generated on {datetime.now().strftime('%B %d, %Y at %H:%M:%S')}",
        subtitle_style
    ))
    content.append(HRFlowable(
        width="100%",
        thickness=2,
        color=colors.HexColor("#1a3a5c")
    ))
    content.append(Spacer(1, 16))

    # System Metadata Table
    content.append(Paragraph("System Information", section_header_style))
    meta_data = [
        ["Model Used", model_used],
        ["Tools Executed", ", ".join(tools_used) if tools_used else "None"],
        ["Retrieval Score", f"{retrieval_score:.4f}"],
        ["Response Time", f"{response_time:.2f} seconds"],
        ["Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]
    meta_table = Table(meta_data, colWidths=[2 * inch, 4.5 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf2f7")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1a3a5c")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    content.append(meta_table)
    content.append(Spacer(1, 16))

    # Query Section
    content.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e0")))
    content.append(Paragraph("User Query", section_header_style))
    content.append(Paragraph(query, body_style))
    content.append(Spacer(1, 8))

    # Agent Reasoning Section
    content.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e0")))
    content.append(Paragraph("Agent Reasoning", section_header_style))
    content.append(Paragraph(agent_reasoning, body_style))
    content.append(Spacer(1, 8))

    # Answer Section
    content.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e0")))
    content.append(Paragraph("AI Generated Answer", section_header_style))

    # Clean answer text for PDF
    clean_answer = answer.replace("**", "").replace("##", "").replace("# ", "")
    for line in clean_answer.split("\n"):
        line = line.strip()
        if line:
            if line.startswith("- ") or line.startswith("• "):
                content.append(Paragraph(f"&bull; {line[2:]}", body_style))
            elif line.startswith("#"):
                content.append(Paragraph(line.lstrip("#").strip(), section_header_style))
            else:
                content.append(Paragraph(line, body_style))

    content.append(Spacer(1, 8))

    # Sources Section
    if sources:
        content.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e0")))
        content.append(Paragraph("Sources Referenced", section_header_style))
        for i, source in enumerate(sources, 1):
            content.append(Paragraph(f"{i}. {source}", meta_style))

    content.append(Spacer(1, 16))

    # Footer
    content.append(HRFlowable(
        width="100%",
        thickness=1,
        color=colors.HexColor("#1a3a5c")
    ))
    content.append(Spacer(1, 8))
    content.append(Paragraph(
        "Generated by Enterprise RAG Intelligence Platform | Powered by Ollama + ChromaDB",
        ParagraphStyle(
            "Footer",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#a0aec0"),
            alignment=TA_CENTER
        )
    ))

    # ── Build PDF ──────────────────────────────────────────────
    doc.build(content)
    logger.success(f"PDF report generated: {filename}")
    return filename