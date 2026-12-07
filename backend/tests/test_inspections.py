import io
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app
from app.services import inspection_service

client = TestClient(app)


def create_test_image(format_name="JPEG", size=(120, 80), color=(200, 50, 50)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=format_name)
    buf.seek(0)
    return buf.getvalue()


def _cleanup_inspection(inspection_id: str, files: list):
    for f in files:
        stored_path = inspection_service.STORAGE_DIR / f["stored_filename"]
        if stored_path.exists():
            stored_path.unlink()
    record_path = inspection_service.INSPECTIONS_DIR / f"{inspection_id}.json"
    if record_path.exists():
        record_path.unlink()


def test_single_image_upload_success():
    img_bytes = create_test_image("JPEG", (300, 400))
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("packaging_front.jpg", img_bytes, "image/jpeg"))],
    )
    assert response.status_code == 201
    data = response.json()
    try:
        assert "inspection_id" in data
        assert data["status"] == "uploaded"
        assert data["total_files"] == 1
        file_meta = data["files"][0]
        assert file_meta["original_filename"] == "packaging_front.jpg"
        assert file_meta["width"] == 300
        assert file_meta["height"] == 400
        assert file_meta["size_bytes"] == len(img_bytes)
        assert file_meta["content_type"] == "image/jpeg"

        detail_res = client.get(f"/api/v1/inspections/{data['inspection_id']}")
        assert detail_res.status_code == 200
        assert detail_res.json()["inspection_id"] == data["inspection_id"]

        file_res = client.get(f"/api/v1/inspections/{data['inspection_id']}/files/{file_meta['file_id']}")
        assert file_res.status_code == 200
        assert file_res.headers["content-type"].startswith("image/jpeg")
    finally:
        _cleanup_inspection(data["inspection_id"], data["files"])


def test_multiple_images_upload_success():
    jpg_bytes = create_test_image("JPEG", (250, 250))
    png_bytes = create_test_image("PNG", (400, 200))
    webp_bytes = create_test_image("WEBP", (150, 150))
    response = client.post(
        "/api/v1/inspections/upload",
        files=[
            ("files", ("front.jpg", jpg_bytes, "image/jpeg")),
            ("files", ("nutrition.png", png_bytes, "image/png")),
            ("files", ("back.webp", webp_bytes, "image/webp")),
        ],
    )
    assert response.status_code == 201
    data = response.json()
    try:
        assert data["total_files"] == 3
        assert len(data["files"]) == 3
        filenames = [f["original_filename"] for f in data["files"]]
        assert "front.jpg" in filenames
        assert "nutrition.png" in filenames
        assert "back.webp" in filenames
    finally:
        _cleanup_inspection(data["inspection_id"], data["files"])


def test_unsupported_file_extension():
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("document.pdf", b"%PDF-1.4 dummy", "application/pdf"))],
    )
    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_unsupported_mime_type():
    img_bytes = create_test_image("JPEG")
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("image.jpg", img_bytes, "text/plain"))],
    )
    assert response.status_code == 400
    assert "Unsupported content type" in response.json()["detail"]


def test_corrupted_image_content():
    corrupted_bytes = b"not a valid jpeg or png binary stream at all"
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("broken.jpg", corrupted_bytes, "image/jpeg"))],
    )
    assert response.status_code == 400
    assert "corrupted or unreadable" in response.json()["detail"]


def test_empty_file_upload():
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("empty.png", b"", "image/png"))],
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_oversized_file_upload():
    huge_bytes = b"\x00" * (10 * 1024 * 1024 + 1)
    response = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("huge.jpg", huge_bytes, "image/jpeg"))],
    )
    assert response.status_code == 400
    assert "exceeds maximum allowed size" in response.json()["detail"]


def test_inspection_not_found_and_custom_mode_guard(monkeypatch, tmp_path):
    missing_detail = client.get("/api/v1/inspections/non-existent-id")
    assert missing_detail.status_code == 404

    empty_custom_dir = tmp_path / "empty_custom_det"
    empty_custom_dir.mkdir()
    monkeypatch.setenv("LABELGUARD_CUSTOM_DET_MODEL_DIR", str(empty_custom_dir))

    img_bytes = create_test_image("JPEG", (160, 160))
    upload_res = client.post(
        "/api/v1/inspections/upload",
        files=[("files", ("sample.jpg", img_bytes, "image/jpeg"))],
    )
    assert upload_res.status_code == 201
    data = upload_res.json()
    try:
        custom_res = client.post(
            f"/api/v1/inspections/{data['inspection_id']}/analyze",
            json={"detector_mode": "custom"},
        )
        assert custom_res.status_code == 400
        assert "Custom detector mode requested" in custom_res.json()["detail"]
    finally:
        _cleanup_inspection(data["inspection_id"], data["files"])
