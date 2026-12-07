import io
from pathlib import Path
from fastapi.testclient import TestClient
from pypdf import PdfReader
from app.main import app
from app.services import inspection_service

client = TestClient(app)

DATASET_DET_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "dataset"
    / "raw"
    / "extracted"
    / "Food Packaging OCR Dataset"
    / "det"
)
SAMPLE_IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "dataset" / "sample_images" / "images"
TEST_IMAGES_DIR = DATASET_DET_DIR / "test" / "images"
TRAIN_IMAGES_DIR = DATASET_DET_DIR / "train" / "images"


def _resolve_sample_image(primary_dir: Path, filename: str, fallback_name: str | None = None) -> Path:
    primary = primary_dir / filename
    if primary.exists():
        return primary
    if fallback_name:
        fallback = SAMPLE_IMAGES_DIR / fallback_name
        if fallback.exists():
            return fallback
    return SAMPLE_IMAGES_DIR / filename


def _cleanup_inspection(inspection_id: str, files: list):
    for f in files:
        stored_path = inspection_service.STORAGE_DIR / f["stored_filename"]
        if stored_path.exists():
            stored_path.unlink()
    record_path = inspection_service.INSPECTIONS_DIR / f"{inspection_id}.json"
    if record_path.exists():
        record_path.unlink()


def test_ocr_environment_status_endpoint():
    response = client.get("/api/v1/inspections/ocr/status")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is True
    assert data["python_version"].startswith("3.12")
    assert data["custom_model_available"] is True
    assert data["default_detector_mode"] == "custom"
    assert data["pretrained_det_model"] == "PP-OCRv5_mobile_det"
    assert data["pretrained_rec_model"] == "PP-OCRv5_mobile_rec"
    assert data["device"] == "cpu"


def test_real_ocr_pipeline_custom_default_comparison_and_pdf_report_e2e():
    sample_a = _resolve_sample_image(TEST_IMAGES_DIR, "0002.jpg", "test_0002.jpg")
    sample_b = _resolve_sample_image(TEST_IMAGES_DIR, "0021.jpg", "test_0021.jpg")
    sample_c = _resolve_sample_image(TRAIN_IMAGES_DIR, "4123.jpg", "train_4123.jpg")
    assert sample_a.exists()
    assert sample_b.exists()
    assert sample_c.exists()

    with open(sample_a, "rb") as fa, open(sample_b, "rb") as fb, open(sample_c, "rb") as fc:
        upload_res = client.post(
            "/api/v1/inspections/upload",
            files=[
                ("files", ("package_0002.jpg", fa.read(), "image/jpeg")),
                ("files", ("package_0021.jpg", fb.read(), "image/jpeg")),
                ("files", ("package_4123.jpg", fc.read(), "image/jpeg")),
            ],
        )

    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    inspection_id = upload_data["inspection_id"]

    try:
        custom_res = client.post(f"/api/v1/inspections/{inspection_id}/analyze")
        assert custom_res.status_code == 200
        custom_analysis = custom_res.json()
        assert custom_analysis["inspection_id"] == inspection_id
        assert custom_analysis["status"] == "analyzed"
        assert custom_analysis["model_info"]["detector_mode"] == "custom"
        assert custom_analysis["model_info"]["detector_model_path"] is not None
        assert "custom_ppocrv5_mobile_det" in custom_analysis["model_info"]["detector_model_path"]
        assert custom_analysis["model_info"]["recognizer_model_name"] == "PP-OCRv5_mobile_rec"
        assert custom_analysis["model_info"]["device"] == "cpu"
        assert custom_analysis["total_images"] == 3
        assert custom_analysis["total_regions_detected"] > 20
        assert custom_analysis["mean_ocr_confidence"] is not None
        assert 0.0 < custom_analysis["mean_ocr_confidence"] <= 1.0

        for img_res in custom_analysis["images"]:
            assert img_res["region_count"] > 0
            for region in img_res["text_regions"]:
                assert region["text"].strip() != ""
                assert 0.0 <= region["confidence"] <= 1.0
                assert len(region["polygon"]) == 4
                for x, y in region["polygon"]:
                    assert 0 <= x <= img_res["image_width"] + 5
                    assert 0 <= y <= img_res["image_height"] + 5

        extracted_map = {f["field_key"]: f for f in custom_analysis["extracted_fields"]}
        assert len(extracted_map) == 12
        assert extracted_map["net_quantity"]["status"] in ("extracted", "uncertain")

        rule_statuses = {r["status"] for r in custom_analysis["compliance_results"]}
        assert rule_statuses.issubset(
            {
                "Detected",
                "Potential issue",
                "Not detected",
                "Requires manual verification",
                "Not applicable",
            }
        )

        pretrained_res = client.post(
            f"/api/v1/inspections/{inspection_id}/analyze",
            json={"detector_mode": "pretrained"},
        )
        assert pretrained_res.status_code == 200
        assert pretrained_res.json()["model_info"]["detector_mode"] == "pretrained"

        detail_res = client.get(f"/api/v1/inspections/{inspection_id}")
        assert detail_res.status_code == 200
        detail_json = detail_res.json()
        assert "custom" in detail_json["analysis_by_mode"]
        assert "pretrained" in detail_json["analysis_by_mode"]

        pdf_res = client.get(f"/api/v1/inspections/{inspection_id}/report.pdf?detector_mode=custom")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF")

        reader = PdfReader(io.BytesIO(pdf_res.content))
        assert len(reader.pages) >= 1
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert inspection_id in pdf_text
        assert "PP-OCRv5_mobile_det" in pdf_text
        assert "custom mode" in pdf_text
        assert "package_0002.jpg" in pdf_text
    finally:
        _cleanup_inspection(inspection_id, upload_data["files"])


def test_real_ocr_pipeline_exif_orientation_handling():
    exif_img = _resolve_sample_image(TEST_IMAGES_DIR, "0070.jpg", "test_0070.jpg")
    assert exif_img.exists()

    with open(exif_img, "rb") as fh:
        upload_res = client.post(
            "/api/v1/inspections/upload",
            files=[("files", ("exif_0070.jpg", fh.read(), "image/jpeg"))],
        )

    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    inspection_id = upload_data["inspection_id"]

    try:
        analyze_res = client.post(f"/api/v1/inspections/{inspection_id}/analyze")
        assert analyze_res.status_code == 200
        analysis = analyze_res.json()
        img_res = analysis["images"][0]
        assert img_res["exif_corrected"] is True
        assert img_res["image_height"] > img_res["image_width"]
        for region in img_res["text_regions"]:
            for x, y in region["polygon"]:
                assert 0 <= x <= img_res["image_width"] + 5
                assert 0 <= y <= img_res["image_height"] + 5
    finally:
        _cleanup_inspection(inspection_id, upload_data["files"])
