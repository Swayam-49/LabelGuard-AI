from app.schemas.inspection import OCRImageResult, OCRTextRegion
from app.services.extraction_service import ExtractionService


def _region(rid: str, text: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> OCRTextRegion:
    return OCRTextRegion(
        region_id=rid,
        text=text,
        confidence=conf,
        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        bbox=[x1, y1, x2, y2],
    )


def test_extract_indian_packaging_fields_across_multiple_images():
    front_img = OCRImageResult(
        file_id="f1",
        original_filename="front.jpg",
        stored_filename="f1.jpg",
        image_width=800,
        image_height=1000,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r1", "MASALA OATS CLASSIC", 0.96, 120, 120, 680, 210),
            _region("r2", "NET WT. 400 g", 0.94, 150, 820, 420, 860),
        ],
        full_text="MASALA OATS CLASSIC\nNET WT. 400 g",
        mean_confidence=0.95,
        region_count=2,
        processing_time_ms=120.0,
    )
    back_img = OCRImageResult(
        file_id="f2",
        original_filename="back.jpg",
        stored_filename="f2.jpg",
        image_width=800,
        image_height=1000,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r3", "Ingredients: Rolled Oats (72%), Salt, Spices, Soy Protein", 0.91, 40, 80, 740, 120),
            _region("r4", "Allergen Advice: Contains Oats and Soy.", 0.92, 40, 140, 600, 175),
            _region("r5", "Nutrition Information Per 100g: Energy 380 kcal, Protein 11.5g", 0.90, 40, 220, 720, 260),
            _region("r6", "M.R.P. Rs. 145.00 (Incl. of all taxes)", 0.93, 40, 340, 560, 380),
            _region("r7", "Mfg. Date: 12/09/2026", 0.89, 40, 400, 350, 435),
            _region("r8", "Best Before 9 months from packaging", 0.91, 40, 445, 520, 480),
            _region("r9", "Batch No: B260912A", 0.88, 40, 490, 340, 525),
            _region("r10", "FSSAI Lic. No. 10012011000123", 0.95, 40, 550, 520, 590),
            _region("r11", "Manufactured by: Healthy Grain Foods Pvt. Ltd., Pune 411001", 0.88, 40, 620, 750, 660),
            _region("r12", "Customer Care: 1800-220-1234 care@healthygrain.example", 0.87, 40, 700, 740, 740),
        ],
        full_text="",
        mean_confidence=0.90,
        region_count=10,
        processing_time_ms=180.0,
    )

    fields = {f.field_key: f for f in ExtractionService.extract_fields([front_img, back_img])}

    assert fields["product_name"].status == "extracted"
    assert "MASALA OATS CLASSIC" in (fields["product_name"].value or "")
    assert fields["mrp"].status == "extracted"
    assert fields["mrp"].normalized_value == "INR 145.00"
    assert fields["net_quantity"].status == "extracted"
    assert fields["net_quantity"].normalized_value == "400 g"
    assert fields["manufacturing_date"].status == "extracted"
    assert fields["manufacturing_date"].normalized_value == "12/09/2026"
    assert fields["expiry_date"].status == "extracted"
    assert "9 months" in (fields["expiry_date"].normalized_value or "")
    assert fields["batch_number"].status == "extracted"
    assert fields["batch_number"].normalized_value == "B260912A"
    assert fields["fssai_license"].status == "extracted"
    assert fields["fssai_license"].normalized_value == "10012011000123"
    assert fields["manufacturer_details"].status == "extracted"
    assert "411001" in (fields["manufacturer_details"].value or "")
    assert fields["customer_care"].status == "extracted"
    assert "1800-220-1234" in (fields["customer_care"].value or "")
    assert fields["ingredients"].status == "extracted"
    assert fields["allergen_declarations"].status == "extracted"
    assert fields["nutritional_information"].status == "extracted"
    assert fields["fssai_license"].evidence[0].file_id == "f2"
    assert fields["net_quantity"].evidence[0].file_id == "f1"


def test_extract_handles_missing_declarations_and_low_confidence():
    img = OCRImageResult(
        file_id="f3",
        original_filename="blurry.jpg",
        stored_filename="f3.jpg",
        image_width=600,
        image_height=600,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r1", "FSSAI Lic. No. 1001201100012", 0.55, 20, 100, 420, 135),
            _region("r2", "MRP Rs. 50", 0.52, 20, 160, 220, 195),
        ],
        full_text="FSSAI Lic. No. 1001201100012\nMRP Rs. 50",
        mean_confidence=0.535,
        region_count=2,
        processing_time_ms=90.0,
    )

    fields = {f.field_key: f for f in ExtractionService.extract_fields([img], low_conf_threshold=0.70)}

    assert fields["fssai_license"].status == "uncertain"
    assert fields["mrp"].status == "uncertain"
    assert fields["ingredients"].value is None
    assert fields["ingredients"].status == "not_detected"
    assert fields["expiry_date"].value is None
    assert fields["expiry_date"].status == "not_detected"
    assert fields["batch_number"].value is None
    assert fields["batch_number"].status == "not_detected"


def test_extract_guards_against_false_positives_and_separates_dates():
    img = OCRImageResult(
        file_id="f4",
        original_filename="pack.jpg",
        stored_filename="f4.jpg",
        image_width=700,
        image_height=900,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r1", "SMALL BATCH ICE CREAM", 0.96, 80, 60, 600, 130),
            _region("r2", "Save Rs. 15 on next pack", 0.92, 80, 180, 450, 210),
            _region("r3", "Energy 250 kcal, Protein 8g, Fat 12g, Sugar 15g", 0.91, 60, 250, 650, 290),
            _region("r4", "8901058852429", 0.95, 60, 340, 300, 375),
            _region("r5", "Mfg: 05/2026 Exp: 11/2026", 0.93, 60, 420, 500, 455),
        ],
        full_text="",
        mean_confidence=0.93,
        region_count=5,
        processing_time_ms=100.0,
    )

    fields = {f.field_key: f for f in ExtractionService.extract_fields([img])}

    assert fields["batch_number"].status == "not_detected"
    assert fields["batch_number"].value is None
    assert fields["mrp"].status == "not_detected"
    assert fields["net_quantity"].status == "not_detected"
    assert fields["fssai_license"].status == "not_detected"
    assert fields["manufacturing_date"].status == "extracted"
    assert fields["manufacturing_date"].normalized_value == "05/2026"
    assert fields["expiry_date"].status == "extracted"
    assert fields["expiry_date"].normalized_value == "11/2026"


def test_extract_flags_conflicting_values_across_multiple_images():
    img1 = OCRImageResult(
        file_id="f5a",
        original_filename="angle1.jpg",
        stored_filename="f5a.jpg",
        image_width=500,
        image_height=500,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r1", "MRP Rs. 45.00 (Incl. of all taxes)", 0.92, 40, 100, 420, 140),
            _region("r2", "Net Wt. 200 g", 0.93, 40, 180, 260, 220),
        ],
        full_text="",
        mean_confidence=0.925,
        region_count=2,
        processing_time_ms=80.0,
    )
    img2 = OCRImageResult(
        file_id="f5b",
        original_filename="angle2.jpg",
        stored_filename="f5b.jpg",
        image_width=500,
        image_height=500,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r3", "MRP Rs. 55.00 (Incl. of all taxes)", 0.91, 40, 100, 420, 140),
            _region("r4", "Net Wt. 250 g", 0.92, 40, 180, 260, 220),
        ],
        full_text="",
        mean_confidence=0.915,
        region_count=2,
        processing_time_ms=80.0,
    )

    fields = {f.field_key: f for f in ExtractionService.extract_fields([img1, img2])}

    assert fields["mrp"].status == "uncertain"
    assert "Conflicting MRP values" in (fields["mrp"].notes or "")
    assert fields["net_quantity"].status == "uncertain"
    assert "Conflicting net quantity values" in (fields["net_quantity"].notes or "")


def test_extract_flags_fragmented_product_name_and_incomplete_expiry():
    img = OCRImageResult(
        file_id="f6",
        original_filename="partial.jpg",
        stored_filename="f6.jpg",
        image_width=400,
        image_height=400,
        exif_corrected=False,
        preprocessing_applied=["exif_orientation_check"],
        text_regions=[
            _region("r1", "EEPROF", 0.77, 80, 40, 260, 120),
            _region("r2", "Use by 24 SEP", 0.94, 80, 200, 240, 230),
        ],
        full_text="",
        mean_confidence=0.855,
        region_count=2,
        processing_time_ms=60.0,
    )

    fields = {f.field_key: f for f in ExtractionService.extract_fields([img])}

    assert fields["product_name"].status == "uncertain"
    assert fields["expiry_date"].status == "uncertain"
    assert "lacks a year" in (fields["expiry_date"].notes or "")

