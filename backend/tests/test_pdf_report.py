import io
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader
from app.core.config import OCRSettings
from app.schemas.inspection import (
    ComplianceRuleResult,
    ComplianceSummary,
    ExtractedField,
    FieldEvidence,
    InspectionAnalysisResponse,
    InspectionDetailResponse,
    OCRImageResult,
    OCRModelInfo,
    OCRTextRegion,
    UploadedFileMetadata,
)
from app.main import app
from app.services import inspection_service
from app.services.pdf_report_service import PDFReportService

client = TestClient(app)


def test_report_pdf_guards_missing_and_unanalyzed_inspections():
    missing_res = client.get("/api/v1/inspections/missing-id-xyz/report.pdf")
    assert missing_res.status_code == 404

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(40, 100, 180)).save(buf, format="JPEG")
    upload_res = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("unanalyzed.jpg", buf.getvalue(), "image/jpeg"))],
    )
    assert upload_res.status_code == 201
    data = upload_res.json()
    try:
        pdf_res = client.get(f"/api/v1/inspections/{data['inspection_id']}/report.pdf")
        assert pdf_res.status_code == 400
        assert "not been analyzed yet" in pdf_res.json()["detail"].lower()
    finally:
        for f in data["files"]:
            p = inspection_service.STORAGE_DIR / f["stored_filename"]
            if p.exists():
                p.unlink()
        rec = inspection_service.INSPECTIONS_DIR / f"{data['inspection_id']}.json"
        if rec.exists():
            rec.unlink()


def test_pdf_report_service_generates_valid_readable_pdf(tmp_path: Path):
    img_path = tmp_path / "pkg.jpg"
    Image.new("RGB", (320, 240), color=(240, 240, 240)).save(img_path, format="JPEG")

    file_meta = UploadedFileMetadata(
        file_id="file-1",
        original_filename="indian_snack_pack.jpg",
        stored_filename="pkg.jpg",
        content_type="image/jpeg",
        size_bytes=img_path.stat().st_size,
        width=320,
        height=240,
    )
    ocr_img = OCRImageResult(
        file_id="file-1",
        original_filename="indian_snack_pack.jpg",
        stored_filename="pkg.jpg",
        image_width=320,
        image_height=240,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            OCRTextRegion(
                region_id="r-1",
                text="MRP ₹ 40.00 (Incl. of all taxes)",
                confidence=0.94,
                polygon=[[10.0, 20.0], [280.0, 20.0], [280.0, 50.0], [10.0, 50.0]],
                bbox=[10.0, 20.0, 280.0, 50.0],
            )
        ],
        full_text="MRP ₹ 40.00 (Incl. of all taxes)",
        mean_confidence=0.94,
        region_count=1,
        processing_time_ms=110.0,
    )
    ev = FieldEvidence(
        file_id="file-1",
        original_filename="indian_snack_pack.jpg",
        text="MRP ₹ 40.00 (Incl. of all taxes)",
        polygon=[[10.0, 20.0], [280.0, 20.0], [280.0, 50.0], [10.0, 50.0]],
        ocr_confidence=0.94,
    )
    analysis = InspectionAnalysisResponse(
        inspection_id="insp-pdf-test-001",
        status="analyzed",
        analyzed_at="2026-12-07T06:00:00+00:00",
        model_info=OCRModelInfo(
            detector_mode="pretrained",
            detector_model_name="PP-OCRv5_mobile_det",
            detector_model_path=None,
            recognizer_model_name="PP-OCRv5_mobile_rec",
            device="cpu",
            ocr_python_version="3.12.4",
        ),
        total_images=1,
        total_regions_detected=1,
        mean_ocr_confidence=0.94,
        images=[ocr_img],
        extracted_fields=[
            ExtractedField(
                field_key="mrp",
                label="Maximum Retail Price (MRP)",
                value="MRP ₹ 40.00 (Incl. of all taxes)",
                normalized_value="INR 40.00",
                status="extracted",
                confidence=0.94,
                evidence=[ev],
                notes="Inclusive of all taxes text detected.",
            )
        ],
        compliance_summary=ComplianceSummary(
            detected_count=1,
            potential_issue_count=0,
            not_detected_count=0,
            manual_verification_count=0,
            not_applicable_count=0,
            overall_guidance="1 declaration detected.",
            disclaimer="Screening assistance only; does not constitute legal certification.",
        ),
        compliance_results=[
            ComplianceRuleResult(
                rule_id="IND-LM-02",
                field_key="mrp",
                title="Maximum Retail Price (MRP) Declaration",
                status="Detected",
                severity="high",
                regulatory_source="Legal Metrology Rules, 2011",
                applicability="Mandatory on retail packages.",
                finding="Declaration detected: INR 40.00",
                evidence=[ev],
            )
        ],
        warnings=["Pretrained baseline model notice."],
    )
    record = InspectionDetailResponse(
        inspection_id="insp-pdf-test-001",
        status="analyzed",
        uploaded_at="2026-12-07T05:59:00+00:00",
        total_files=1,
        files=[file_meta],
        analysis=analysis,
        analysis_by_mode={"pretrained": analysis},
    )

    pdf_bytes = PDFReportService.generate_inspection_pdf(record=record, storage_dir=tmp_path)
    assert pdf_bytes.startswith(b"%PDF")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    extracted_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "LabelGuard AI" in extracted_pdf_text
    assert "insp-pdf-test-001" in extracted_pdf_text
    assert "PP-OCRv5_mobile_det" in extracted_pdf_text
    assert "pretrained mode" in extracted_pdf_text
    assert "INR 40.00" in extracted_pdf_text
    assert "Screening assistance only" in extracted_pdf_text


def test_custom_model_availability_config_check(tmp_path: Path):
    custom_dir = tmp_path / "custom_det"
    custom_dir.mkdir()
    settings = OCRSettings(
        ocr_python="python",
        ocr_worker_script=tmp_path / "run_ocr.py",
        detector_mode="pretrained",
        pretrained_det_model_name="PP-OCRv5_mobile_det",
        pretrained_rec_model_name="PP-OCRv5_mobile_rec",
        custom_det_model_dir=custom_dir,
        custom_det_model_name="PP-OCRv5_mobile_det",
        device="cpu",
        low_confidence_threshold=0.70,
        ocr_timeout_seconds=180,
    )
    assert settings.is_custom_model_available() is False

    (custom_dir / "inference.json").write_text("{}", encoding="utf-8")
    assert settings.is_custom_model_available() is False

    (custom_dir / "inference.pdiparams").write_bytes(b"params")
    assert settings.is_custom_model_available() is True


def test_pdf_thumbnail_exif_and_polygon_alignment(tmp_path: Path):
    from app.services.pdf_report_service import _build_annotated_thumbnail

    img_path = tmp_path / "exif_rot.jpg"
    raw = Image.new("RGB", (400, 200), color=(255, 255, 255))
    exif = raw.getexif()
    exif[274] = 6
    raw.save(img_path, format="JPEG", exif=exif)

    ocr_img = OCRImageResult(
        file_id="f-exif",
        original_filename="exif_rot.jpg",
        stored_filename="exif_rot.jpg",
        image_width=200,
        image_height=400,
        exif_corrected=True,
        preprocessing_applied=["exif_orientation_check", "exif_transpose"],
        text_regions=[
            OCRTextRegion(
                region_id="r1",
                text="MRP Rs. 20",
                confidence=0.92,
                polygon=[[20.0, 300.0], [180.0, 300.0], [180.0, 360.0], [20.0, 360.0]],
                bbox=[20.0, 300.0, 180.0, 360.0],
            )
        ],
        full_text="MRP Rs. 20",
        mean_confidence=0.92,
        region_count=1,
        processing_time_ms=50.0,
    )

    thumb_buf = _build_annotated_thumbnail(img_path, ocr_img)
    assert thumb_buf is not None
    with Image.open(thumb_buf) as thumb:
        assert thumb.size == (200, 400)
        pixel = thumb.getpixel((100, 300))
        assert pixel[0] < 100 and pixel[2] > 120

