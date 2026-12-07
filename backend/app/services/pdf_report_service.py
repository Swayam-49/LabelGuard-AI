"""PDF inspection report generator built on ReportLab and Pillow.

Produces downloadable audit reports containing EXIF-corrected product thumbnails with
OCR polygon overlays, statutory declaration tables, compliance findings, and disclaimers.
"""

import io
from pathlib import Path
from typing import List, Optional
from xml.sax.saxutils import escape

from fastapi import HTTPException, status
from PIL import Image, ImageDraw, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.inspection import (
    ComplianceRuleResult,
    InspectionAnalysisResponse,
    InspectionDetailResponse,
    OCRImageResult,
)


def _safe_text(text: Optional[str]) -> str:
    if text is None:
        return "Not detected"
    normalized = text.replace("\u20b9", "Rs. ").replace("\u2013", "-").replace("\u2014", "-")
    ascii_safe = normalized.encode("latin-1", errors="replace").decode("latin-1")
    return escape(ascii_safe)


def _format_conf(conf: Optional[float]) -> str:
    if conf is None:
        return "N/A"
    return f"{conf * 100:.1f}%"


def _build_annotated_thumbnail(image_path: Path, ocr_image: Optional[OCRImageResult], max_w_px: int = 720) -> Optional[io.BytesIO]:
    if not image_path.exists():
        return None
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        if ocr_image and ocr_image.text_regions:
            draw = ImageDraw.Draw(img)
            stroke_w = max(2, round(max(img.width, img.height) / 300))
            for reg in ocr_image.text_regions:
                if len(reg.polygon) >= 3:
                    pts = [(float(pt[0]), float(pt[1])) for pt in reg.polygon]
                    outline = "#0284c7" if reg.confidence >= 0.70 else "#d97706"
                    draw.polygon(pts, outline=outline, width=stroke_w)
        if img.width > max_w_px:
            ratio = max_w_px / float(img.width)
            img = img.resize((max_w_px, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        return buf


class PDFReportService:
    @staticmethod
    def generate_inspection_pdf(
        record: InspectionDetailResponse,
        storage_dir: Path,
        detector_mode: Optional[str] = None,
    ) -> bytes:
        analysis: Optional[InspectionAnalysisResponse] = None
        if detector_mode:
            mode_key = detector_mode.strip().lower()
            analysis = record.analysis_by_mode.get(mode_key)
            if analysis is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No analysis results found for detector mode '{mode_key}' on inspection '{record.inspection_id}'.",
                )
        else:
            analysis = record.analysis

        if analysis is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Inspection has not been analyzed yet. Run OCR analysis before generating a report.",
            )

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=14 * mm,
            rightMargin=14 * mm,
            topMargin=14 * mm,
            bottomMargin=14 * mm,
            title=f"LabelGuard AI Inspection Report - {record.inspection_id}",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "LGTitle",
            parent=styles["Heading1"],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "LGSub",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
        )
        section_style = ParagraphStyle(
            "LGSection",
            parent=styles["Heading2"],
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=10,
            spaceAfter=5,
        )
        cell_style = ParagraphStyle(
            "LGCell",
            parent=styles["Normal"],
            fontSize=8,
            leading=10.5,
            textColor=colors.HexColor("#0f172a"),
        )
        cell_muted = ParagraphStyle(
            "LGCellMuted",
            parent=styles["Normal"],
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#475569"),
        )
        disclaimer_style = ParagraphStyle(
            "LGDisclaimer",
            parent=styles["Normal"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#7c2d12"),
        )

        story: List[object] = []

        story.append(Paragraph("LabelGuard AI - Packaging Label Inspection Report", title_style))
        story.append(
            Paragraph(
                _safe_text(
                    f"Inspection ID: {record.inspection_id} | Report Generated from Verified OCR Results"
                ),
                subtitle_style,
            )
        )

        meta_rows = [
            [
                Paragraph("<b>Inspection Date (UTC)</b>", cell_style),
                Paragraph(_safe_text(analysis.analyzed_at), cell_style),
                Paragraph("<b>Total Images</b>", cell_style),
                Paragraph(str(analysis.total_images), cell_style),
            ],
            [
                Paragraph("<b>Detector Model</b>", cell_style),
                Paragraph(
                    _safe_text(f"{analysis.model_info.detector_model_name} ({analysis.model_info.detector_mode} mode)"),
                    cell_style,
                ),
                Paragraph("<b>Recognizer Model</b>", cell_style),
                Paragraph(_safe_text(analysis.model_info.recognizer_model_name), cell_style),
            ],
            [
                Paragraph("<b>Execution Device</b>", cell_style),
                Paragraph(_safe_text(analysis.model_info.device.upper()), cell_style),
                Paragraph("<b>Mean OCR Recognition Conf.</b>", cell_style),
                Paragraph(
                    f"{_format_conf(analysis.mean_ocr_confidence)} ({analysis.total_regions_detected} regions)",
                    cell_style,
                ),
            ],
        ]
        meta_table = Table(meta_rows, colWidths=[36 * mm, 64 * mm, 36 * mm, 46 * mm])
        meta_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(meta_table)
        story.append(Spacer(1, 6))

        disclaimer_box = Table(
            [[Paragraph(f"<b>Scope &amp; Legal Disclaimer:</b> {_safe_text(analysis.compliance_summary.disclaimer)}", disclaimer_style)]],
            colWidths=[182 * mm],
        )
        disclaimer_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff7ed")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#ea580c")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(disclaimer_box)

        if analysis.warnings:
            story.append(Spacer(1, 5))
            warn_text = "<br/>".join(f"- {_safe_text(w)}" for w in analysis.warnings)
            warn_box = Table(
                [[Paragraph(f"<b>System &amp; Uncertainty Notices:</b><br/>{warn_text}", cell_style)]],
                colWidths=[182 * mm],
            )
            warn_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fefce8")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#ca8a04")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(warn_box)

        story.append(Paragraph("1. Product Photographs &amp; Detected Text Regions", section_style))
        ocr_by_id = {img.file_id: img for img in analysis.images}
        photo_cells = []
        for idx, file_meta in enumerate(record.files, start=1):
            ocr_img = ocr_by_id.get(file_meta.file_id)
            thumb_buf = _build_annotated_thumbnail(storage_dir / file_meta.stored_filename, ocr_img)
            caption = (
                f"<b>{idx}. {_safe_text(file_meta.original_filename)}</b><br/>"
                f"{ocr_img.image_width if ocr_img else file_meta.width}x"
                f"{ocr_img.image_height if ocr_img else file_meta.height} px | "
                f"Regions: {ocr_img.region_count if ocr_img else 0} | "
                f"Conf: {_format_conf(ocr_img.mean_confidence if ocr_img else None)}"
            )
            if thumb_buf is not None:
                with Image.open(thumb_buf) as probe:
                    pw, ph = probe.size
                thumb_buf.seek(0)
                max_w = 82 * mm
                max_h = 62 * mm
                scale = min(max_w / float(pw), max_h / float(ph))
                rl_img = RLImage(thumb_buf, width=pw * scale, height=ph * scale)
                photo_cells.append([rl_img, Spacer(1, 3), Paragraph(caption, cell_muted)])
            else:
                photo_cells.append([Paragraph(f"Image file missing: {_safe_text(file_meta.original_filename)}", cell_muted)])

        photo_rows = []
        for i in range(0, len(photo_cells), 2):
            pair = photo_cells[i : i + 2]
            if len(pair) == 1:
                pair.append([Paragraph("", cell_muted)])
            photo_rows.append(pair)

        if photo_rows:
            photo_table = Table(photo_rows, colWidths=[91 * mm, 91 * mm])
            photo_table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(photo_table)

        story.append(Paragraph("2. Screening Summary &amp; Items Requiring Manual Review", section_style))
        summary = analysis.compliance_summary
        summary_data = [
            [
                Paragraph("<b>Detected</b>", cell_style),
                Paragraph("<b>Potential Issue</b>", cell_style),
                Paragraph("<b>Manual Review</b>", cell_style),
                Paragraph("<b>Not Detected</b>", cell_style),
                Paragraph("<b>Not Applicable</b>", cell_style),
            ],
            [
                Paragraph(str(summary.detected_count), cell_style),
                Paragraph(str(summary.potential_issue_count), cell_style),
                Paragraph(str(summary.manual_verification_count), cell_style),
                Paragraph(str(summary.not_detected_count), cell_style),
                Paragraph(str(summary.not_applicable_count), cell_style),
            ],
        ]
        summary_table = Table(summary_data, colWidths=[36.4 * mm] * 5)
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(summary_table)
        story.append(Spacer(1, 5))

        review_items: List[ComplianceRuleResult] = [
            r
            for r in analysis.compliance_results
            if r.status in ("Potential issue", "Requires manual verification")
        ]
        if review_items:
            review_lines = "<br/>".join(
                f"- <b>[{_safe_text(item.status)}] {_safe_text(item.rule_id)} ({_safe_text(item.title)}):</b> {_safe_text(item.finding)}"
                for item in review_items
            )
            story.append(Paragraph(f"<b>Flagged Review Items:</b><br/>{review_lines}", cell_style))
        else:
            story.append(Paragraph("No specific potential issues or manual verification flags were raised beyond standard screening review.", cell_style))

        story.append(Paragraph("3. Extracted Packaging Declarations", section_style))
        field_rows = [
            [
                Paragraph("<b>Declaration</b>", cell_style),
                Paragraph("<b>Status</b>", cell_style),
                Paragraph("<b>OCR Recognition Conf.</b>", cell_style),
                Paragraph("<b>Extracted / Normalized Value</b>", cell_style),
            ]
        ]
        for field in analysis.extracted_fields:
            val_parts = []
            if field.value:
                val_parts.append(_safe_text(field.value))
            else:
                val_parts.append("<i>Not detected (null)</i>")
            if field.normalized_value and field.normalized_value != field.value:
                val_parts.append(f"<br/><b>Normalized:</b> {_safe_text(field.normalized_value)}")
            if field.notes:
                val_parts.append(f"<br/><font color='#475569'>{_safe_text(field.notes)}</font>")
            field_rows.append(
                [
                    Paragraph(_safe_text(field.label), cell_style),
                    Paragraph(_safe_text(field.status), cell_style),
                    Paragraph(_format_conf(field.confidence), cell_style),
                    Paragraph("".join(val_parts), cell_style),
                ]
            )

        fields_table = Table(field_rows, colWidths=[38 * mm, 24 * mm, 20 * mm, 100 * mm], repeatRows=1)
        fields_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(fields_table)

        story.append(Paragraph("4. Rule-Based Inspection Findings &amp; Supporting Evidence", section_style))
        rule_rows = [
            [
                Paragraph("<b>Rule</b>", cell_style),
                Paragraph("<b>Status</b>", cell_style),
                Paragraph("<b>Finding &amp; Evidence</b>", cell_style),
                Paragraph("<b>Regulatory Basis</b>", cell_style),
            ]
        ]
        for rule in analysis.compliance_results:
            ev_summary = ""
            if rule.evidence:
                quoted = "; ".join(
                    f"\"{_safe_text(ev.text)}\" ({_safe_text(ev.original_filename)}, {_format_conf(ev.ocr_confidence)})"
                    for ev in rule.evidence[:3]
                )
                ev_summary = f"<br/><b>Evidence:</b> {quoted}"
            rule_rows.append(
                [
                    Paragraph(f"<b>{_safe_text(rule.rule_id)}</b><br/>{_safe_text(rule.title)}", cell_style),
                    Paragraph(_safe_text(rule.status), cell_style),
                    Paragraph(f"{_safe_text(rule.finding)}{ev_summary}", cell_style),
                    Paragraph(_safe_text(rule.regulatory_source), cell_muted),
                ]
            )

        rules_table = Table(rule_rows, colWidths=[36 * mm, 28 * mm, 76 * mm, 42 * mm], repeatRows=1)
        rules_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(rules_table)

        doc.build(story)
        return buffer.getvalue()
