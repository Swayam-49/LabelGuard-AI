"""Rule-based Indian packaging compliance screening engine (FSSAI 2020 & Legal Metrology 2011).

Maps extracted declarations and cross-field checks (e.g., allergen presence vs. declaration,
MFG vs. expiry chronology) into five explicit status categories for manual reviewer triage.
"""

import re
from datetime import date
from typing import Dict, List, Optional, Tuple
from app.rules.indian_packaging_rules import COMPLIANCE_DISCLAIMER, REGULATORY_RULES, RegulatoryRuleDefinition
from app.schemas.inspection import (
    ComplianceRuleResult,
    ComplianceStatus,
    ComplianceSummary,
    ExtractedField,
)

COMMON_ALLERGEN_KEYWORDS = (
    "milk",
    "dairy",
    "lactose",
    "wheat",
    "gluten",
    "barley",
    "rye",
    "oat",
    "soy",
    "soya",
    "peanut",
    "groundnut",
    "almond",
    "cashew",
    "walnut",
    "hazelnut",
    "pistachio",
    "tree nut",
    "egg",
    "fish",
    "shrimp",
    "prawn",
    "crustacean",
    "sesame",
    "mustard",
    "sulphite",
    "sulfite",
)


def _parse_year_month(raw: Optional[str]) -> Optional[Tuple[int, int]]:
    if not raw:
        return None
    m_dmy = re.search(r"\b(\d{1,2})[\s/\-.](\d{1,2})[\s/\-.](\d{2,4})\b", raw)
    if m_dmy:
        month = int(m_dmy.group(2))
        year = int(m_dmy.group(3))
        if year < 100:
            year += 2000
        if 1 <= month <= 12:
            return (year, month)
    m_my = re.search(r"\b(\d{2})[\s/\-.](\d{4})\b", raw)
    if m_my:
        month = int(m_my.group(1))
        year = int(m_my.group(2))
        if 1 <= month <= 12:
            return (year, month)
    return None


def _evaluate_rule(
    rule: RegulatoryRuleDefinition,
    fields_map: Dict[str, ExtractedField],
    low_conf_threshold: float,
) -> ComplianceRuleResult:
    field = fields_map.get(rule.field_key)
    if field is None:
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Not detected",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding="Field evaluator returned no record for the uploaded image(s).",
            evidence=[],
        )

    if rule.field_key == "allergen_declarations":
        ingredients_field = fields_map.get("ingredients")
        ing_text = (ingredients_field.value or "").lower() if ingredients_field else ""
        detected_allergens = [kw for kw in COMMON_ALLERGEN_KEYWORDS if re.search(rf"\b{re.escape(kw)}s?\b", ing_text)]

        if field.status == "extracted":
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Detected",
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=f"Allergen declaration text detected: '{field.value}'.",
                evidence=field.evidence,
            )
        if field.status == "uncertain":
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Requires manual verification",
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=field.notes or "Allergen cue had low OCR confidence; manual review needed.",
                evidence=field.evidence,
            )
        if detected_allergens:
            sample_list = ", ".join(detected_allergens[:4])
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Potential issue",
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=(
                    f"Ingredients text references potential allergen term(s) ({sample_list}), "
                    "but no explicit allergen declaration statement was detected by OCR."
                ),
                evidence=ingredients_field.evidence if ingredients_field else [],
            )
        if ingredients_field and ingredients_field.status == "extracted":
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Not applicable",
                severity="info",
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding="Extracted ingredients text did not contain common major allergen keywords; verify cross-contact warnings manually.",
                evidence=ingredients_field.evidence,
            )
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Requires manual verification",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding="Neither an allergen statement nor a complete ingredients list was detected in OCR output.",
            evidence=[],
        )

    if field.status == "not_detected":
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Not detected",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding=(
                f"{rule.title} was not detected in OCR output from the uploaded image(s). "
                "Do not assume it is absent from the physical package; it may appear on another panel or be obscured."
            ),
            evidence=[],
        )

    if field.notes and ("Conflicting" in field.notes or "Multiple" in field.notes):
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Potential issue",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding=field.notes,
            evidence=field.evidence,
        )

    if rule.field_key == "expiry_date" and field.normalized_value:
        mfg_field = fields_map.get("manufacturing_date")
        is_relative_duration = bool(re.search(r"\b\d+\s*(?:months?|days?|years?)\b", field.normalized_value, re.IGNORECASE))
        if is_relative_duration and (mfg_field is None or mfg_field.status != "extracted"):
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Requires manual verification",
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=(
                    f"Relative shelf-life duration detected ('{field.normalized_value}'), "
                    "but manufacturing/packing date was not reliably extracted to determine the exact expiry date."
                ),
                evidence=field.evidence,
            )
        mfg_ym = _parse_year_month(mfg_field.normalized_value if mfg_field else None)
        exp_ym = _parse_year_month(field.normalized_value)
        if mfg_ym and exp_ym and exp_ym < mfg_ym:
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Potential issue",
                severity="high",
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=f"Extracted expiry ({field.normalized_value}) appears earlier than manufacturing date ({mfg_field.normalized_value if mfg_field else ''}).",
                evidence=field.evidence,
            )

    if rule.field_key == "fssai_license" and field.value:
        digits = field.normalized_value or ""
        if len(digits) != 14 or not digits.startswith(("1", "2")):
            status: ComplianceStatus = (
                "Potential issue" if (field.confidence or 0.0) >= 0.85 else "Requires manual verification"
            )
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status=status,
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=field.notes or f"Detected FSSAI-anchored number '{digits}' does not match 14-digit FSSAI format.",
                evidence=field.evidence,
            )

    if rule.field_key == "net_quantity" and field.value and field.notes and "Non-metric" in field.notes:
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Potential issue",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding="Imperial net quantity unit detected without metric units (g/kg/ml/l) required under Indian Legal Metrology rules.",
            evidence=field.evidence,
        )

    if rule.field_key == "mrp" and field.status == "extracted" and field.value:
        has_tax_phrase = bool(re.search(r"incl(?:usive)?\.?\s*(?:of)?\s*all\s*tax", field.value, re.IGNORECASE))
        if not has_tax_phrase:
            return ComplianceRuleResult(
                rule_id=rule.rule_id,
                field_key=rule.field_key,
                title=rule.title,
                status="Requires manual verification",
                severity=rule.severity,
                regulatory_source=rule.regulatory_source,
                applicability=rule.applicability,
                finding=(
                    f"MRP amount detected ({field.normalized_value}), but mandatory 'inclusive of all taxes' wording "
                    "was not matched on the same OCR line."
                ),
                evidence=field.evidence,
            )

    if field.status == "uncertain" or (field.confidence is not None and field.confidence < low_conf_threshold):
        conf_str = f"{field.confidence:.2f}" if field.confidence is not None else "N/A"
        return ComplianceRuleResult(
            rule_id=rule.rule_id,
            field_key=rule.field_key,
            title=rule.title,
            status="Requires manual verification",
            severity=rule.severity,
            regulatory_source=rule.regulatory_source,
            applicability=rule.applicability,
            finding=field.notes or f"Extracted with low OCR confidence ({conf_str}); verify evidence text manually.",
            evidence=field.evidence,
        )

    return ComplianceRuleResult(
        rule_id=rule.rule_id,
        field_key=rule.field_key,
        title=rule.title,
        status="Detected",
        severity="info" if rule.severity == "low" else rule.severity,
        regulatory_source=rule.regulatory_source,
        applicability=rule.applicability,
        finding=f"Declaration detected in OCR output: '{field.normalized_value or field.value}'.",
        evidence=field.evidence,
    )


class ComplianceService:
    @staticmethod
    def assess(
        extracted_fields: List[ExtractedField],
        low_conf_threshold: float = 0.70,
    ) -> Tuple[ComplianceSummary, List[ComplianceRuleResult]]:
        fields_map = {f.field_key: f for f in extracted_fields}
        results = [_evaluate_rule(rule, fields_map, low_conf_threshold) for rule in REGULATORY_RULES]

        detected_count = sum(1 for r in results if r.status == "Detected")
        potential_issue_count = sum(1 for r in results if r.status == "Potential issue")
        not_detected_count = sum(1 for r in results if r.status == "Not detected")
        manual_verification_count = sum(1 for r in results if r.status == "Requires manual verification")
        not_applicable_count = sum(1 for r in results if r.status == "Not applicable")

        if potential_issue_count > 0:
            guidance = (
                f"{potential_issue_count} potential compliance issue(s) and "
                f"{manual_verification_count} item(s) requiring manual verification were flagged from OCR output."
            )
        elif manual_verification_count > 0 or not_detected_count > 0:
            guidance = (
                f"{detected_count} declaration(s) detected cleanly; "
                f"{manual_verification_count} require manual verification and "
                f"{not_detected_count} were not detected in uploaded panels."
            )
        else:
            guidance = "All evaluated declarations were detected in the uploaded image(s); review extracted evidence to confirm accuracy."

        summary = ComplianceSummary(
            detected_count=detected_count,
            potential_issue_count=potential_issue_count,
            not_detected_count=not_detected_count,
            manual_verification_count=manual_verification_count,
            not_applicable_count=not_applicable_count,
            overall_guidance=guidance,
            disclaimer=COMPLIANCE_DISCLAIMER,
        )
        return summary, results
