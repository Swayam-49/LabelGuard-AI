from dataclasses import dataclass
from typing import Literal, Tuple

SeverityLevel = Literal["high", "medium", "low", "info"]

COMPLIANCE_DISCLAIMER = (
    "LabelGuard AI provides automated OCR-based screening assistance only. "
    "It does not constitute official legal certification or definitive FSSAI or Legal Metrology compliance verification. "
    "OCR recognition confidence reflects character-read certainty on detected regions, not measured detection accuracy or probability of legal compliance. "
    "Absence of a declaration in OCR output does not confirm its absence from the physical package."
)


@dataclass(frozen=True)
class RegulatoryRuleDefinition:
    rule_id: str
    field_key: str
    title: str
    severity: SeverityLevel
    regulatory_source: str
    applicability: str
    required_for_indian_retail: bool


REGULATORY_RULES: Tuple[RegulatoryRuleDefinition, ...] = (
    RegulatoryRuleDefinition(
        rule_id="IND-LM-01",
        field_key="product_name",
        title="Product Name / Common Generic Name Declaration",
        severity="high",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(1); Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(1)(b)",
        applicability="Mandatory on the principal display panel of pre-packaged foods.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-LM-02",
        field_key="mrp",
        title="Maximum Retail Price (MRP) Declaration",
        severity="high",
        regulatory_source="Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(1)(e)",
        applicability="Mandatory on all retail pre-packaged commodities sold in India, including 'inclusive of all taxes' wording.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-LM-03",
        field_key="net_quantity",
        title="Net Quantity in Standard Metric Units",
        severity="high",
        regulatory_source="Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(1)(c); FSS (Labelling and Display) Regulations, 2020 — Reg. 5(5)",
        applicability="Mandatory net weight, volume, or count in standard metric units (g, kg, ml, l).",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-LM-04",
        field_key="manufacturing_date",
        title="Date of Manufacture or Packing",
        severity="medium",
        regulatory_source="Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(1)(d); FSS (Labelling and Display) Regulations, 2020 — Reg. 5(10)",
        applicability="Required for packaged food commodities except exempt categories (e.g., certain alcoholic beverages or very small packs).",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-01",
        field_key="expiry_date",
        title="Expiry / Best Before / Use-By Date Declaration",
        severity="high",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(10)",
        applicability="Mandatory on packaged food products to establish shelf life and consumer safety.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-02",
        field_key="batch_number",
        title="Batch / Lot / Code Identification",
        severity="medium",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(8)",
        applicability="Mandatory traceability identifier for recall and lot tracking.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-03",
        field_key="fssai_license",
        title="FSSAI 14-Digit License Number & Logo Context",
        severity="high",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(7)",
        applicability="Mandatory 14-digit FSSAI license number for food businesses operating in India; pictorial FSSAI logo requires separate visual inspection.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-LM-05",
        field_key="manufacturer_details",
        title="Manufacturer / Packer / Importer Details",
        severity="high",
        regulatory_source="Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(1)(a); FSS (Labelling and Display) Regulations, 2020 — Reg. 5(6)",
        applicability="Mandatory complete name and address of manufacturer, packer, or importer.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-LM-06",
        field_key="customer_care",
        title="Consumer Care Contact Details",
        severity="medium",
        regulatory_source="Legal Metrology (Packaged Commodities) Rules, 2011 — Rule 6(2); FSS (Labelling and Display) Regulations, 2020 — Reg. 5(6)",
        applicability="Mandatory phone number, email, or consumer grievance contact address for retail packages.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-04",
        field_key="ingredients",
        title="List of Ingredients Declaration",
        severity="high",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(2)",
        applicability="Mandatory in descending order of weight/volume for multi-ingredient packaged foods; single-ingredient foods may be exempt.",
        required_for_indian_retail=True,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-05",
        field_key="allergen_declarations",
        title="Allergen Declaration",
        severity="high",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(14)",
        applicability="Mandatory only when known allergens (cereals with gluten, milk, soy, nuts, peanut, egg, fish, crustacea, sulphites) are present as ingredients or cross-contact risk.",
        required_for_indian_retail=False,
    ),
    RegulatoryRuleDefinition(
        rule_id="IND-FSSAI-06",
        field_key="nutritional_information",
        title="Nutritional Information Panel",
        severity="medium",
        regulatory_source="FSS (Labelling and Display) Regulations, 2020 — Reg. 5(3)",
        applicability="Mandatory per 100g/100ml or per serving values (Energy, Protein, Carbohydrate, Sugars, Fat, Sodium), except exempt single-ingredient/small packs.",
        required_for_indian_retail=True,
    ),
)
