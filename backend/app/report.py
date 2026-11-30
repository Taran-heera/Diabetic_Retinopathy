"""Clinical PDF report generation."""
from __future__ import annotations

import base64
import io
import time
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#0b2530")
TEAL = colors.HexColor("#0a6b72")
MUTED = colors.HexColor("#4a6470")
LINE = colors.HexColor("#cfdfe2")
TINT = colors.HexColor("#eaf5f4")
WARN = colors.HexColor("#fff1ec")
GRADE_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


def _styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle("T", parent=s["Title"], fontName="Helvetica-Bold", fontSize=19, textColor=TEAL, alignment=0, spaceAfter=2))
    s.add(ParagraphStyle("Sub", parent=s["Normal"], fontSize=9, textColor=MUTED, leading=12))
    s.add(ParagraphStyle("H", parent=s["Heading2"], fontSize=11.5, textColor=TEAL, spaceBefore=10, spaceAfter=5))
    s.add(ParagraphStyle("Body", parent=s["Normal"], fontSize=9, textColor=INK, leading=12.5))
    s.add(ParagraphStyle("Small", parent=s["Normal"], fontSize=8, textColor=MUTED, leading=11))
    s.add(ParagraphStyle("Cell", parent=s["Normal"], fontSize=8.5, textColor=INK, leading=11))
    s.add(ParagraphStyle("CellB", parent=s["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=TEAL, leading=11))
    return s


def _table(rows, widths, header=False):
    table = Table(rows, colWidths=widths)
    style = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), TINT))
    table.setStyle(TableStyle(style))
    return table


def _image(data: Any, width: float, height: float):
    if isinstance(data, str) and data.startswith("data:image"):
        return ReportImage(io.BytesIO(base64.b64decode(data.split(",", 1)[1])), width=width, height=height)
    return None


def build_report_pdf(result: dict[str, Any], context: dict[str, str], reviews: list[dict[str, Any]]) -> bytes:
    s = _styles()
    P = lambda text, style="Cell": Paragraph(escape(str(text)), s[style])  # noqa: E731
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                            title="Diabetic retinopathy screening report")
    prediction, quality, triage = result.get("prediction", {}), result.get("quality", {}), result.get("triage", {})
    explain, model = result.get("explainability", {}), result.get("model", {})
    story: list[Any] = [
        Paragraph("Diabetic Retinopathy Screening Report", s["T"]),
        Paragraph("RetinaGuard decision-support system · Sri Ramakrishna Engineering College", s["Sub"]),
        Paragraph("Kartheepan S, Shrijith A, Taran Pal Singh Heera", s["Sub"]),
        Spacer(1, 4),
        Paragraph(f"Generated {time.strftime('%d %B %Y, %H:%M')} · Case {escape(str(result.get('id', '-'))[:8])} · "
                  f"Model {escape(str(model.get('name', '-')))} {escape(str(model.get('version', '')))}", s["Small"]),
        Paragraph("Screening summary", s["H"]),
    ]
    set_text = ", ".join(prediction.get("prediction_set", [])) or "-"
    rows = [
        [P("AI grade", "CellB"), P(prediction.get("label", "-")), P(f"{float(prediction.get('confidence', 0)) * 100:.1f}% calibrated confidence")],
        [P("Plausible grades", "CellB"), P(set_text), P(f"{float(prediction.get('set_coverage', 0.9)) * 100:.0f}% conformal coverage")],
        [P("Referable DR", "CellB"), P("Yes" if prediction.get("referable_dr", prediction.get("referable")) else "No"),
         P(f"P = {float(prediction.get('referable_probability', 0)) * 100:.1f}% (threshold {float(prediction.get('referable_threshold', 0.5)) * 100:.0f}%)")],
        [P("Image quality", "CellB"), P(quality.get("label", "-")), P(f"{float(quality.get('score', 0)) * 100:.0f}/100")],
        [P("Pathway", "CellB"), P(str(triage.get("outcome", "-")).replace("_", " ").title()), P("Clinician confirmation required")],
    ]
    dme = prediction.get("dme")
    if dme:
        rows.insert(3, [P("Macular oedema", "CellB"), P(dme.get("label", "-")),
                        P(f"P = {float(dme['probability']) * 100:.1f}% (threshold {float(dme['threshold']) * 100:.0f}%); confirm with OCT")])
    if prediction.get("severity_index") is not None:
        rows.insert(1, [P("Severity index", "CellB"), P(f"{float(prediction['severity_index']):.2f} / 4.00"), P("Ordinal head (continuous)")])
    story.append(_table(rows, [38 * mm, 52 * mm, 86 * mm]))

    story.append(Paragraph("Grade probabilities", s["H"]))
    probs = prediction.get("probabilities", [])
    story.append(_table([[P(p.get("label", ""), "CellB") for p in probs], [P(f"{float(p.get('value', 0)) * 100:.1f}%") for p in probs]],
                        [35.2 * mm] * max(1, len(probs)), header=True))
    reasons = triage.get("reason", [])
    if reasons:
        story.append(Paragraph("Why this pathway", s["H"]))
        for reason in reasons:
            story.append(Paragraph("• " + escape(str(reason)), s["Body"]))

    story.append(Paragraph("Explainable AI evidence", s["H"]))
    heat = _image(explain.get("heatmap"), 78 * mm, 78 * mm)
    copy = [Paragraph(escape(str(explain.get(k, ""))), s["Small"]) for k in ("method", "focus_summary", "interpretation", "limitations")]
    if heat:
        side = Table([[heat, copy]], colWidths=[82 * mm, 94 * mm])
        side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(side)
    else:
        story.extend(copy)

    if reviews:
        story.append(Paragraph("Clinician reads", s["H"]))
        rows = [[P("Reader", "CellB"), P("Role", "CellB"), P("Grade", "CellB"), P("Type", "CellB"), P("Notes", "CellB")]]
        for r in reviews:
            rows.append([P(r.get("reviewer_name", "")), P(r.get("role", "")), P(GRADE_NAMES[int(r.get("grade", 0))]),
                         P("Adjudication" if r.get("is_adjudication") else "Independent"), P(r.get("notes", "") or "-")])
        story.append(_table(rows, [34 * mm, 30 * mm, 32 * mm, 26 * mm, 54 * mm], header=True))

    context_rows = [[P(k.replace("_", " ").title(), "CellB"), P(v)] for k, v in context.items() if v]
    if context_rows:
        story.append(Paragraph("Clinical context provided", s["H"]))
        story.append(_table(context_rows, [50 * mm, 126 * mm]))

    story.append(Paragraph("Safety guidance", s["H"]))
    guide = _table([
        [P("DO", "CellB"), P("Arrange an eye-care appointment; bring previous reports, medication list and recent HbA1c / blood-pressure readings.")],
        [P("DO", "CellB"), P("Seek same-day care for sudden vision loss, flashes, a shower of floaters, eye pain or a curtain-like shadow.")],
        [P("DO NOT", "CellB"), P("Delay professional assessment or self-treat because of this report.")],
        [P("DO NOT", "CellB"), P("Read the heatmap as a confirmed lesion map or as a cause of symptoms.")],
    ], [24 * mm, 152 * mm])
    guide.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 1), TINT), ("BACKGROUND", (0, 2), (0, 3), WARN)]))
    story.append(guide)
    story.append(Spacer(1, 8))
    story.append(Paragraph(escape(str(result.get("disclaimer", ""))), s["Small"]))
    doc.build(story)
    return buffer.getvalue()
