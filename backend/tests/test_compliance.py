from app.schemas.inspection import FieldEvidence
from app.schemas.inspection import ExtractedField
from app.services.compliance_service import ComplianceService


def _evidence(file_id: str, text: str, conf: float) -> list[FieldEvidence]:
    return [
        FieldEvidence(
            file_id=file_id,
            original_filename="sample.jpg",
            text=text,
            polygon=[[10.0, 10.0], [100.0, 10.0], [100.0, 40.0], [10.0, 40.0]],
            ocr_confidence=conf,
        )
    ]


def test_compliance_statuses_cover_all_five_states():
    fields = [
        ExtractedField(
            field_key="product_name",
            label="Product Name",
            value="CRUNCHY GRANOLA",
            normalized_value="CRUNCHY GRANOLA",
            status="extracted",
            confidence=0.95,
            evidence=_evidence("f1", "CRUNCHY GRANOLA", 0.95),
        ),
        ExtractedField(
            field_key="mrp",
            label="MRP",
            value="MRP Rs. 99.00",
            normalized_value="INR 99.00",
            status="extracted",
            confidence=0.92,
            evidence=_evidence("f1", "MRP Rs. 99.00", 0.92),
            notes="MRP value detected; verify 'inclusive of all taxes' text visibility.",
        ),
        ExtractedField(
            field_key="net_quantity",
            label="Net Quantity",
            value="NET WT 14 OZ",
            normalized_value="14 OZ",
            status="extracted",
            confidence=0.91,
            evidence=_evidence("f1", "NET WT 14 OZ", 0.91),
            notes="Non-metric quantity unit detected without metric equivalent.",
        ),
        ExtractedField(
            field_key="fssai_license",
            label="FSSAI License Number",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
        ),
        ExtractedField(
            field_key="ingredients",
            label="Ingredients",
            value="Ingredients: Sugar, Cocoa Butter",
            normalized_value="Sugar, Cocoa Butter",
            status="extracted",
            confidence=0.90,
            evidence=_evidence("f1", "Ingredients: Sugar, Cocoa Butter", 0.90),
        ),
        ExtractedField(
            field_key="allergen_declarations",
            label="Allergen Declarations",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
        ),
    ]

    summary, results = ComplianceService.assess(fields, low_conf_threshold=0.70)
    by_key = {r.field_key: r for r in results}

    assert by_key["product_name"].status == "Detected"
    assert by_key["net_quantity"].status == "Potential issue"
    assert by_key["mrp"].status == "Requires manual verification"
    assert by_key["fssai_license"].status == "Not detected"
    assert "Do not assume it is absent from the physical package" in by_key["fssai_license"].finding
    assert by_key["allergen_declarations"].status == "Not applicable"
    assert "does not constitute official legal certification" in summary.disclaimer.lower()


def test_compliance_flags_missing_allergen_statement_when_allergens_in_ingredients():
    fields = [
        ExtractedField(
            field_key="ingredients",
            label="Ingredients",
            value="Ingredients: Wheat Flour, Milk Solids, Soy Lecithin",
            normalized_value="Wheat Flour, Milk Solids, Soy Lecithin",
            status="extracted",
            confidence=0.93,
            evidence=_evidence("f1", "Ingredients: Wheat Flour, Milk Solids, Soy Lecithin", 0.93),
        ),
        ExtractedField(
            field_key="allergen_declarations",
            label="Allergen Declarations",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
        ),
    ]
    _, results = ComplianceService.assess(fields, low_conf_threshold=0.70)
    by_key = {r.field_key: r for r in results}
    assert by_key["allergen_declarations"].status == "Potential issue"
    assert "wheat" in by_key["allergen_declarations"].finding.lower()


def test_compliance_flags_chronological_date_inversion_and_conflicts():
    fields = [
        ExtractedField(
            field_key="manufacturing_date",
            label="Manufacturing Date",
            value="Mfg: 10/2026",
            normalized_value="10/2026",
            status="extracted",
            confidence=0.92,
            evidence=_evidence("f1", "Mfg: 10/2026", 0.92),
        ),
        ExtractedField(
            field_key="expiry_date",
            label="Expiry Date",
            value="Exp: 05/2026",
            normalized_value="05/2026",
            status="extracted",
            confidence=0.92,
            evidence=_evidence("f1", "Exp: 05/2026", 0.92),
        ),
        ExtractedField(
            field_key="mrp",
            label="MRP",
            value="MRP Rs. 45.00",
            normalized_value="INR 45.00",
            status="uncertain",
            confidence=0.90,
            evidence=_evidence("f1", "MRP Rs. 45.00", 0.90),
            notes="Conflicting MRP values detected across images (INR 45.00, INR 55.00); manual verification required.",
        ),
    ]
    _, results = ComplianceService.assess(fields, low_conf_threshold=0.70)
    by_key = {r.field_key: r for r in results}
    assert by_key["expiry_date"].status == "Potential issue"
    assert "earlier than manufacturing date" in by_key["expiry_date"].finding.lower()
    assert by_key["mrp"].status == "Potential issue"


def test_compliance_flags_relative_shelf_life_without_mfg_date():
    fields = [
        ExtractedField(
            field_key="expiry_date",
            label="Expiry Date",
            value="Best Before 9 months from packaging",
            normalized_value="9 months from packaging",
            status="extracted",
            confidence=0.93,
            evidence=_evidence("f1", "Best Before 9 months from packaging", 0.93),
        ),
    ]
    _, results = ComplianceService.assess(fields, low_conf_threshold=0.70)
    by_key = {r.field_key: r for r in results}
    assert by_key["expiry_date"].status == "Requires manual verification"
    assert "manufacturing/packing date was not reliably extracted" in by_key["expiry_date"].finding.lower()

