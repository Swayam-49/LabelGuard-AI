"""Deterministic statutory declaration parser for Indian food packaging OCR outputs.

Groups spatial polygons into reading lines, normalizes Unicode/numeric tokens, and
extracts 12 FSSAI and Legal Metrology fields with source-region provenance and uncertainty checks.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from app.schemas.inspection import ExtractedField, FieldEvidence, OCRImageResult, OCRTextRegion


@dataclass
class LineGroup:
    file_id: str
    original_filename: str
    text: str
    regions: List[OCRTextRegion]
    y_center: float
    x_min: float
    height: float
    confidence: float


NUTRIENT_LINE_KEYWORDS = (
    "nutrition",
    "nutritional",
    "energy",
    "calories",
    "kcal",
    "protein",
    "carbohydrate",
    "sugar",
    "sugars",
    "total fat",
    "saturated fat",
    "trans fat",
    "cholesterol",
    "sodium",
    "dietary fibre",
    "dietary fiber",
    "serving size",
    "per 100",
    "per serve",
    "% rda",
    "daily value",
)

SECTION_STOP_KEYWORDS = (
    "nutrition",
    "nutritional",
    "allergen",
    "allergy",
    "storage",
    "keep refrigerated",
    "best before",
    "use by",
    "exp",
    "mfg",
    "pkd",
    "manufactured",
    "packed by",
    "marketed by",
    "customer care",
    "consumer care",
    "mrp",
    "m.r.p",
    "fssai",
    "net wt",
    "net qty",
    "batch",
    "lot no",
)

BOILERPLATE_PRODUCT_TOKENS = (
    "new",
    "pack",
    "offer",
    "free",
    "save",
    "mrp",
    "net wt",
    "net qty",
    "fssai",
    "lic",
    "ingredients",
    "nutrition",
    "best before",
    "mfg",
    "pkd",
    "exp",
    "batch",
    "manufactured",
    "customer care",
    "vegetarian",
    "keep refrigerated",
    "tear here",
    "open here",
)


def _group_image_lines(image: OCRImageResult) -> List[LineGroup]:
    if not image.text_regions:
        return []

    enriched: List[Tuple[float, float, float, OCRTextRegion]] = []
    for region in image.text_regions:
        x_min, y_min, x_max, y_max = region.bbox
        y_center = (y_min + y_max) / 2.0
        height = max(1.0, y_max - y_min)
        enriched.append((y_center, x_min, height, region))

    enriched.sort(key=lambda item: (item[0], item[1]))

    clusters: List[List[Tuple[float, float, float, OCRTextRegion]]] = []
    for item in enriched:
        y_center, _, height, _ = item
        placed = False
        for cluster in clusters:
            avg_y = sum(c[0] for c in cluster) / len(cluster)
            avg_h = sum(c[2] for c in cluster) / len(cluster)
            if abs(y_center - avg_y) <= 0.55 * max(height, avg_h):
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    lines: List[LineGroup] = []
    for cluster in clusters:
        cluster.sort(key=lambda item: item[1])
        regions = [item[3] for item in cluster]
        raw_joined = " ".join(r.text.strip() for r in regions if r.text.strip())
        text = unicodedata.normalize("NFKC", raw_joined)
        if not text:
            continue
        avg_y = sum(item[0] for item in cluster) / len(cluster)
        avg_h = sum(item[2] for item in cluster) / len(cluster)
        x_min = min(item[1] for item in cluster)
        min_conf = min(r.confidence for r in regions)
        lines.append(
            LineGroup(
                file_id=image.file_id,
                original_filename=image.original_filename,
                text=text,
                regions=regions,
                y_center=avg_y,
                x_min=x_min,
                height=avg_h,
                confidence=round(min_conf, 4),
            )
        )
    lines.sort(key=lambda line: (line.y_center, line.x_min))
    return lines


def _to_evidence(line: LineGroup, matching_regions: Optional[List[OCRTextRegion]] = None) -> List[FieldEvidence]:
    target_regions = matching_regions if matching_regions else line.regions
    return [
        FieldEvidence(
            file_id=line.file_id,
            original_filename=line.original_filename,
            text=r.text,
            polygon=r.polygon,
            ocr_confidence=round(r.confidence, 4),
        )
        for r in target_regions[:4]
    ]


def _normalize_digits_only(raw: str) -> str:
    cleaned = re.sub(r"[\s\-.:]", "", raw)
    return re.sub(r"\D", "", cleaned)


def _normalize_digits_with_ocr_map(raw: str) -> Tuple[str, bool]:
    cleaned = re.sub(r"[\s\-.:]", "", raw)
    trans = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8"})
    mapped = cleaned.translate(trans)
    digits = re.sub(r"\D", "", mapped)
    raw_digits = re.sub(r"\D", "", cleaned)
    used_substitution = digits != raw_digits
    return digits, used_substitution


def _confidence_status(
    value: Optional[str],
    confidence: Optional[float],
    low_conf_threshold: float,
    force_uncertain: bool = False,
) -> str:
    if not value:
        return "not_detected"
    if force_uncertain or (confidence is not None and confidence < low_conf_threshold):
        return "uncertain"
    return "extracted"


def _extract_product_name(
    images: List[OCRImageResult],
    lines_by_image: Dict[str, List[LineGroup]],
    low_conf_threshold: float,
) -> ExtractedField:
    candidates: List[Tuple[float, LineGroup]] = []
    for image in images:
        lines = lines_by_image.get(image.file_id, [])
        if not lines:
            continue
        max_h = max(line.height for line in lines)
        for line in lines:
            clean = re.sub(r"\s+", " ", line.text).strip()
            alpha_chars = sum(1 for ch in clean if ch.isalpha())
            if alpha_chars < 3:
                continue
            lower = clean.lower()
            if any(tok == lower or lower.startswith(f"{tok}:") for tok in BOILERPLATE_PRODUCT_TOKENS):
                continue
            if re.search(r"\b(fssai|lic\.?\s*no|mrp|m\.r\.p|net\s*wt|best\s*before|use\s*by|batch\s*no|ingredients|nutrition)\b", lower):
                continue
            top_bias = 1.15 if line.y_center <= image.image_height * 0.55 else 0.85
            height_ratio = line.height / max(1.0, max_h)
            score = height_ratio * top_bias * (0.5 + 0.5 * line.confidence)
            if height_ratio >= 0.35:
                candidates.append((score, line))

    if not candidates:
        return ExtractedField(
            field_key="product_name",
            label="Product Name",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
            notes="No prominent principal product title could be reliably isolated from detected text.",
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_line = candidates[0][1]
    same_image_lines = lines_by_image.get(top_line.file_id, [])
    grouped_lines = [top_line]
    for candidate_line in same_image_lines:
        if candidate_line is top_line:
            continue
        if (
            abs(candidate_line.y_center - top_line.y_center) <= top_line.height * 2.2
            and candidate_line.height >= top_line.height * 0.65
            and sum(1 for ch in candidate_line.text if ch.isalpha()) >= 3
            and not re.search(r"\b(mrp|fssai|net\s*wt|ingredients|nutrition|exp|mfg)\b", candidate_line.text.lower())
        ):
            grouped_lines.append(candidate_line)

    grouped_lines.sort(key=lambda ln: ln.y_center)
    value = " ".join(ln.text for ln in grouped_lines[:2]).strip()
    conf = round(min(ln.confidence for ln in grouped_lines[:2]), 4)
    evidence: List[FieldEvidence] = []
    for ln in grouped_lines[:2]:
        evidence.extend(_to_evidence(ln))

    alpha_words = re.findall(r"[A-Za-z]+", value)
    clean_multiword = (
        value.isascii()
        and len(alpha_words) >= 2
        and sum(1 for w in alpha_words if len(w) >= 3 and re.search(r"[aeiouyAEIOUY]", w)) >= 2
        and not re.search(r"[A-Za-z]\d+[A-Za-z]|\d+[A-Za-z]{2,}", value)
    )
    force_uncertain = (not clean_multiword) or (conf < max(low_conf_threshold, 0.90))
    status = _confidence_status(value, conf, low_conf_threshold, force_uncertain=force_uncertain)
    if status == "uncertain":
        note = (
            f"Prominent display text candidate (OCR recognition confidence {conf:.2f}) may reflect a stylized logo "
            "or partial fragment; verify product name manually against the front panel."
        )
    else:
        note = "Candidate inferred from largest principal text regions; confirm against front display panel."
    return ExtractedField(
        field_key="product_name",
        label="Product Name",
        value=value,
        normalized_value=value,
        status=status,
        confidence=conf,
        evidence=evidence[:6],
        notes=note,
    )


def _extract_mrp(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    explicit_pattern = re.compile(
        r"(?:M\.?\s*R\.?\s*P\.?|Max\.?\s*Retail\s*Price)\s*(?:[:.\-]|\s)*(?:Rs\.?|INR|₹|Re\.?)?\s*(\d{1,6}(?:[.,]\d{1,2})?)(?!\s*(?:%|kg|g|gm|gms|ml|l|ltr|kcal|kj|/))",
        re.IGNORECASE,
    )
    currency_pattern = re.compile(
        r"(?:₹|Rs\.?|INR)\s*(\d{1,6}(?:[.,]\d{1,2})?)(?!\s*(?:%|kg|g|gm|gms|ml|l|ltr|kcal|kj|/))",
        re.IGNORECASE,
    )
    promo_pattern = re.compile(r"\b(?:save|off|cashback|discount|win|free|worth)\b", re.IGNORECASE)

    explicit_candidates: List[Tuple[str, LineGroup, bool]] = []
    for line in all_lines:
        match = explicit_pattern.search(line.text)
        if match:
            amount = match.group(1).replace(",", "")
            try:
                numeric_val = float(amount)
            except ValueError:
                continue
            has_currency = bool(re.search(r"(?:₹|Rs\.?|INR)", line.text, re.IGNORECASE))
            if not has_currency and "." not in amount and 1900 <= numeric_val <= 2099:
                continue
            has_tax_phrase = bool(re.search(r"incl(?:usive)?\.?\s*(?:of)?\s*all\s*tax", line.text, re.IGNORECASE))
            explicit_candidates.append((f"INR {amount}", line, has_tax_phrase))

    if explicit_candidates:
        distinct_norms = sorted({item[0] for item in explicit_candidates})
        primary_norm, primary_line, has_tax_phrase = explicit_candidates[0]
        if len(distinct_norms) > 1:
            evidence: List[FieldEvidence] = []
            for _, ln, _ in explicit_candidates[:3]:
                evidence.extend(_to_evidence(ln))
            min_conf = round(min(ln.confidence for _, ln, _ in explicit_candidates), 4)
            return ExtractedField(
                field_key="mrp",
                label="Maximum Retail Price (MRP)",
                value=primary_line.text,
                normalized_value=primary_norm,
                status="uncertain",
                confidence=min_conf,
                evidence=evidence[:6],
                notes=f"Conflicting MRP values detected across images ({', '.join(distinct_norms)}); manual verification required.",
            )

        status = _confidence_status(primary_line.text, primary_line.confidence, low_conf_threshold)
        note = "Inclusive of all taxes text detected." if has_tax_phrase else "MRP value detected; verify 'inclusive of all taxes' text visibility."
        return ExtractedField(
            field_key="mrp",
            label="Maximum Retail Price (MRP)",
            value=primary_line.text,
            normalized_value=primary_norm,
            status=status,
            confidence=primary_line.confidence,
            evidence=_to_evidence(primary_line),
            notes=note,
        )

    for line in all_lines:
        if promo_pattern.search(line.text):
            continue
        match = currency_pattern.search(line.text)
        if match:
            amount = match.group(1).replace(",", "")
            return ExtractedField(
                field_key="mrp",
                label="Maximum Retail Price (MRP)",
                value=line.text,
                normalized_value=f"INR {amount}",
                status="uncertain",
                confidence=line.confidence,
                evidence=_to_evidence(line),
                notes="Currency amount detected without explicit 'MRP' keyword; verify it is retail price and not promotional text.",
            )

    return ExtractedField(
        field_key="mrp",
        label="Maximum Retail Price (MRP)",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No MRP declaration detected in OCR text.",
    )


def _extract_net_quantity(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    anchored_pattern = re.compile(
        r"(?:Net\s*(?:Wt\.?|Weight|Qty\.?|Quantity|Vol\.?|Volume|Contents?))\s*[:.\-]?\s*(.{2,40})",
        re.IGNORECASE,
    )
    unit_pattern = re.compile(
        r"\b(\d+(?:[.,]\d+)?)\s*(kg|g|gm|gms|grams?|mg|ml|l|ltr|litres?|liters?|oz|fl\.?\s*oz|lb|lbs|pcs|pieces|units?|packs?)\b(?!\s*%)",
        re.IGNORECASE,
    )

    anchored_candidates: List[Tuple[str, LineGroup, Optional[str]]] = []
    for line in all_lines:
        lower = line.text.lower()
        if any(kw in lower for kw in NUTRIENT_LINE_KEYWORDS):
            continue
        anchored = anchored_pattern.search(line.text)
        if anchored:
            span_text = anchored.group(1)
            unit_match = unit_pattern.search(span_text) or unit_pattern.search(line.text)
            if not unit_match:
                continue
            norm = f"{unit_match.group(1)} {unit_match.group(2)}"
            notes = None
            if unit_match.group(2).lower() in ("oz", "lb", "lbs", "fl oz", "fl. oz"):
                all_units = unit_pattern.findall(line.text)
                metric_pairs = [
                    u for u in all_units
                    if u[1].lower() in ("kg", "g", "gm", "gms", "gram", "grams", "ml", "l", "ltr", "litre", "litres", "liter", "liters")
                ]
                if not metric_pairs:
                    notes = "Non-metric quantity unit detected without metric equivalent."
                else:
                    norm = f"{metric_pairs[-1][0]} {metric_pairs[-1][1]}"
            anchored_candidates.append((norm, line, notes))

    if anchored_candidates:
        distinct_norms = sorted({item[0].lower() for item in anchored_candidates})
        primary_norm, primary_line, primary_notes = anchored_candidates[0]
        if len(distinct_norms) > 1:
            evidence: List[FieldEvidence] = []
            for _, ln, _ in anchored_candidates[:3]:
                evidence.extend(_to_evidence(ln))
            min_conf = round(min(ln.confidence for _, ln, _ in anchored_candidates), 4)
            return ExtractedField(
                field_key="net_quantity",
                label="Net Quantity",
                value=primary_line.text,
                normalized_value=primary_norm,
                status="uncertain",
                confidence=min_conf,
                evidence=evidence[:6],
                notes=f"Conflicting net quantity values detected across images ({', '.join(distinct_norms)}); manual verification required.",
            )

        status = _confidence_status(primary_line.text, primary_line.confidence, low_conf_threshold)
        return ExtractedField(
            field_key="net_quantity",
            label="Net Quantity",
            value=primary_line.text,
            normalized_value=primary_norm,
            status=status,
            confidence=primary_line.confidence,
            evidence=_to_evidence(primary_line),
            notes=primary_notes,
        )

    for line in all_lines:
        lower = line.text.lower()
        if any(kw in lower for kw in NUTRIENT_LINE_KEYWORDS):
            continue
        if re.search(r"\b(?:serving|per\s+\d+|rda|recommended)\b", lower):
            continue
        unit_match = unit_pattern.search(line.text)
        if unit_match and unit_match.group(2).lower() not in ("mg", "oz", "lb", "lbs"):
            norm = f"{unit_match.group(1)} {unit_match.group(2)}"
            return ExtractedField(
                field_key="net_quantity",
                label="Net Quantity",
                value=line.text,
                normalized_value=norm,
                status="uncertain",
                confidence=line.confidence,
                evidence=_to_evidence(line),
                notes="Quantity unit detected without explicit 'Net Wt' / 'Net Qty' prefix; verify against serving/ingredient weight.",
            )

    return ExtractedField(
        field_key="net_quantity",
        label="Net Quantity",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No net quantity declaration detected in OCR text.",
    )


def _extract_manufacturing_date(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    mfg_pattern = re.compile(
        r"(?:Mfg\.?|Mfd\.?|Date\s*of\s*(?:Mfg|Manufacture|Packing)|Manuf(?:actured|acturing)?|Pkd\.?|Pkg\.?|Packed(?:\s*on)?|DOM)\s*(?:Date)?\s*[:.\-]?\s*(.+?)(?=\b(?:Exp(?:iry)?|Use\s*By|Best\s*Before|B\.?B\.?|MRP|M\.R\.P|Batch|Lot)\b|$)",
        re.IGNORECASE,
    )
    date_token = re.compile(
        r"\b(?:\d{1,2}[\s/\-.]\d{1,2}[\s/\-.]\d{2,4}|\d{1,2}[\s/\-.](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s/\-.]?\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s/\-.]?\d{2,4}|\d{2}[\s/\-.]\d{4})\b",
        re.IGNORECASE,
    )

    candidates: List[Tuple[str, LineGroup, bool]] = []
    for line in all_lines:
        match = mfg_pattern.search(line.text)
        if match:
            tail = match.group(1).strip()
            date_match = date_token.search(tail)
            if not date_match:
                continue
            norm = date_match.group(0).strip()
            candidates.append((norm, line, False))

    if candidates:
        distinct = sorted({c[0].lower() for c in candidates})
        norm, line, _ = candidates[0]
        if len(distinct) > 1:
            evidence: List[FieldEvidence] = []
            for _, ln, _ in candidates[:3]:
                evidence.extend(_to_evidence(ln))
            return ExtractedField(
                field_key="manufacturing_date",
                label="Manufacturing / Packing Date",
                value=line.text,
                normalized_value=norm,
                status="uncertain",
                confidence=round(min(ln.confidence for _, ln, _ in candidates), 4),
                evidence=evidence[:6],
                notes=f"Multiple manufacturing/packing dates detected across images ({', '.join(distinct)}); manual verification required.",
            )
        status = _confidence_status(line.text, line.confidence, low_conf_threshold)
        return ExtractedField(
            field_key="manufacturing_date",
            label="Manufacturing / Packing Date",
            value=line.text,
            normalized_value=norm,
            status=status,
            confidence=line.confidence,
            evidence=_to_evidence(line),
            notes=None,
        )

    for line in all_lines:
        match = mfg_pattern.search(line.text)
        if match and match.group(1).strip():
            tail = match.group(1).strip()
            return ExtractedField(
                field_key="manufacturing_date",
                label="Manufacturing / Packing Date",
                value=line.text,
                normalized_value=tail[:32],
                status="uncertain",
                confidence=line.confidence,
                evidence=_to_evidence(line),
                notes="Manufacturing/packing label found without standard numeric/month date token.",
            )

    return ExtractedField(
        field_key="manufacturing_date",
        label="Manufacturing / Packing Date",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No manufacturing or packing date declaration detected in OCR text.",
    )


def _extract_expiry_date(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    exp_pattern = re.compile(
        r"(?:Exp(?:iry)?\.?|Use\s*By|Best\s*Before|B\.?B\.?|Shelf\s*Life|Consume\s*(?:within|before))\s*(?:Date)?\s*[:.\-]?\s*(.*?)(?=\b(?:Mfg|Mfd|Pkd|Packed|MRP|M\.R\.P|Batch|Lot)\b|$)",
        re.IGNORECASE,
    )
    date_or_duration = re.compile(
        r"(?:\d{1,2}[\s/\-.]\d{1,2}[\s/\-.]\d{2,4}|\d{1,2}[\s/\-.](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s/\-.]?\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s/\-.]?\d{2,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*|\d{2}[\s/\-.]\d{4}|\d+\s*(?:months?|days?|years?)\s*(?:from\s*.*)?)",
        re.IGNORECASE,
    )

    candidates: List[Tuple[Optional[str], str, float, List[LineGroup], bool, Optional[str]]] = []
    day_month_no_year = re.compile(
        r"^(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2})$",
        re.IGNORECASE,
    )
    for idx, line in enumerate(all_lines):
        match = exp_pattern.search(line.text)
        if match:
            tail = match.group(1).strip()
            combined = line.text
            evidence_lines = [line]
            if not tail and idx + 1 < len(all_lines) and all_lines[idx + 1].file_id == line.file_id:
                next_line = all_lines[idx + 1]
                if date_or_duration.search(next_line.text):
                    tail = next_line.text.strip()
                    combined = f"{line.text} {next_line.text}"
                    evidence_lines.append(next_line)
            date_match = date_or_duration.search(tail)
            norm = date_match.group(0).strip() if date_match else (tail[:40] if tail else None)
            conf = round(min(ln.confidence for ln in evidence_lines), 4)
            incomplete_note: Optional[str] = None
            force_uncertain = False
            if norm is None or date_match is None:
                force_uncertain = True
                incomplete_note = "Expiry/best-before cue detected without a complete date or shelf-life duration; manual verification required."
            elif day_month_no_year.fullmatch(norm):
                force_uncertain = True
                incomplete_note = f"Incomplete expiry date ('{norm}') lacks a year; manual verification required."
            candidates.append((norm, combined, conf, evidence_lines, force_uncertain, incomplete_note))

    if candidates:
        valid_norms = sorted({c[0].lower() for c in candidates if c[0]})
        norm, combined, conf, evidence_lines, force_uncertain, incomplete_note = candidates[0]
        evidence: List[FieldEvidence] = []
        for ln in evidence_lines:
            evidence.extend(_to_evidence(ln))
        if len(valid_norms) > 1:
            return ExtractedField(
                field_key="expiry_date",
                label="Expiry / Best Before",
                value=combined,
                normalized_value=norm,
                status="uncertain",
                confidence=round(min(c[2] for c in candidates), 4),
                evidence=evidence[:6],
                notes=f"Conflicting expiry/best-before values detected across images ({', '.join(valid_norms)}); manual verification required.",
            )
        status = _confidence_status(combined, conf, low_conf_threshold, force_uncertain=force_uncertain)
        return ExtractedField(
            field_key="expiry_date",
            label="Expiry / Best Before",
            value=combined,
            normalized_value=norm,
            status=status,
            confidence=conf,
            evidence=evidence[:6],
            notes=incomplete_note,
        )

    return ExtractedField(
        field_key="expiry_date",
        label="Expiry / Best Before",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No expiry or best-before declaration detected in OCR text.",
    )


def _extract_batch_number(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    batch_pattern = re.compile(
        r"(?:Batch\s*(?:No\.?|Code|ID|#)|Lot\s*(?:No\.?|Code|ID|#)|B\.?\s*No\.?|L\.?\s*No\.?|BN\s*[:.\-])\s*[:.\-]?\s*([A-Z0-9][A-Z0-9\-/]{1,20})|\b(?:Batch|Lot)\s*[:.\-]\s*([A-Z0-9][A-Z0-9\-/]{1,20})",
        re.IGNORECASE,
    )
    candidates: List[Tuple[str, LineGroup]] = []
    for line in all_lines:
        match = batch_pattern.search(line.text)
        if match:
            code = (match.group(1) or match.group(2) or "").strip()
            if not code or not re.search(r"\d", code):
                continue
            if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", code) or re.fullmatch(r"[12]\d{13}", code):
                continue
            candidates.append((code.upper(), line))

    if candidates:
        distinct = sorted({c[0] for c in candidates})
        code, line = candidates[0]
        if len(distinct) > 1:
            evidence: List[FieldEvidence] = []
            for _, ln in candidates[:3]:
                evidence.extend(_to_evidence(ln))
            return ExtractedField(
                field_key="batch_number",
                label="Batch / Lot Number",
                value=line.text,
                normalized_value=code,
                status="uncertain",
                confidence=round(min(ln.confidence for _, ln in candidates), 4),
                evidence=evidence[:6],
                notes=f"Conflicting batch/lot numbers detected across images ({', '.join(distinct)}); manual verification required.",
            )
        status = _confidence_status(line.text, line.confidence, low_conf_threshold)
        return ExtractedField(
            field_key="batch_number",
            label="Batch / Lot Number",
            value=line.text,
            normalized_value=code,
            status=status,
            confidence=line.confidence,
            evidence=_to_evidence(line),
            notes=None,
        )

    return ExtractedField(
        field_key="batch_number",
        label="Batch / Lot Number",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No batch or lot number declaration detected in OCR text.",
    )


def _extract_fssai_license(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    fssai_context_pattern = re.compile(
        r"(?:FSSAI|F\.?S\.?S\.?A\.?I\.?|FSSL|Lic\.?\s*No\.?|License\s*No\.?)\s*[:.\-]?\s*([0-9OIlSB\s\-]{8,22})",
        re.IGNORECASE,
    )
    raw_14_digit = re.compile(r"\b([12]\d{13})\b")

    anchored_valid: List[Tuple[str, LineGroup, bool]] = []
    anchored_invalid: List[Tuple[Optional[str], LineGroup, str]] = []

    for line in all_lines:
        ctx = fssai_context_pattern.search(line.text)
        if ctx:
            digits, used_sub = _normalize_digits_with_ocr_map(ctx.group(1))
            if len(digits) == 14 and digits[0] in ("1", "2"):
                anchored_valid.append((digits, line, used_sub))
            else:
                anchored_invalid.append(
                    (
                        digits if digits else None,
                        line,
                        f"FSSAI/license context detected but extracted {len(digits)} digits starting with '{digits[:1]}' instead of valid 14-digit FSSAI number starting with 1 or 2.",
                    )
                )

    if anchored_valid:
        distinct = sorted({c[0] for c in anchored_valid})
        digits, line, used_sub = anchored_valid[0]
        if len(distinct) > 1:
            evidence: List[FieldEvidence] = []
            for _, ln, _ in anchored_valid[:3]:
                evidence.extend(_to_evidence(ln))
            return ExtractedField(
                field_key="fssai_license",
                label="FSSAI License Number",
                value=line.text,
                normalized_value=digits,
                status="uncertain",
                confidence=round(min(ln.confidence for _, ln, _ in anchored_valid), 4),
                evidence=evidence[:6],
                notes=f"Conflicting 14-digit FSSAI numbers detected across images ({', '.join(distinct)}); manual verification required.",
            )
        status = _confidence_status(line.text, line.confidence, low_conf_threshold, force_uncertain=used_sub)
        note = "14-digit license matched after OCR character normalization; manual verification required." if used_sub else "Exact 14-digit license pattern matched with FSSAI/license context."
        return ExtractedField(
            field_key="fssai_license",
            label="FSSAI License Number",
            value=line.text,
            normalized_value=digits,
            status=status,
            confidence=line.confidence,
            evidence=_to_evidence(line),
            notes=note,
        )

    if anchored_invalid:
        digits, line, msg = anchored_invalid[0]
        return ExtractedField(
            field_key="fssai_license",
            label="FSSAI License Number",
            value=line.text,
            normalized_value=digits,
            status="uncertain",
            confidence=line.confidence,
            evidence=_to_evidence(line),
            notes=msg,
        )

    for line in all_lines:
        compact = re.sub(r"\s+", "", line.text)
        m = raw_14_digit.search(compact)
        if m and not re.match(r"^890\d{10}$", m.group(1)):
            return ExtractedField(
                field_key="fssai_license",
                label="FSSAI License Number",
                value=line.text,
                normalized_value=m.group(1),
                status="uncertain",
                confidence=line.confidence,
                evidence=_to_evidence(line),
                notes="14-digit sequence detected without explicit 'FSSAI' or 'Lic. No.' anchor; verify it is not a barcode.",
            )

    return ExtractedField(
        field_key="fssai_license",
        label="FSSAI License Number",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No FSSAI license number detected in OCR text.",
    )


def _extract_manufacturer_details(
    lines_by_image: Dict[str, List[LineGroup]],
    low_conf_threshold: float,
) -> ExtractedField:
    mfg_anchor = re.compile(
        r"\b(?:Manufactured\s*by|Mfd\.?\s*by|Mfg\.?\s*by|Packed\s*by|Pkd\.?\s*by|Marketed\s*by|Imported\s*by|Distributed\s*by|Regd\.?\s*Office)\b",
        re.IGNORECASE,
    )
    stop_anchor = re.compile(
        r"\b(?:Customer\s*Care|Consumer\s*Care|Feedback|Toll\s*Free|Ingredients|Nutrition|MRP|Best\s*Before|Batch)\b",
        re.IGNORECASE,
    )

    for image_lines in lines_by_image.values():
        for idx, line in enumerate(image_lines):
            if mfg_anchor.search(line.text):
                collected = [line]
                for offset in range(1, 4):
                    if idx + offset >= len(image_lines):
                        break
                    nxt = image_lines[idx + offset]
                    if stop_anchor.search(nxt.text):
                        break
                    collected.append(nxt)
                combined = ", ".join(ln.text for ln in collected)
                conf = round(min(ln.confidence for ln in collected), 4)
                has_pin = bool(re.search(r"\b[1-9]\d{5}\b", combined))
                status = _confidence_status(combined, conf, low_conf_threshold)
                note = "PIN code detected in address block." if has_pin else "Manufacturer/distributor cue found; verify complete street address and PIN code."
                evidence: List[FieldEvidence] = []
                for ln in collected:
                    evidence.extend(_to_evidence(ln))
                return ExtractedField(
                    field_key="manufacturer_details",
                    label="Manufacturer / Packer Details",
                    value=combined,
                    normalized_value=combined,
                    status=status,
                    confidence=conf,
                    evidence=evidence[:6],
                    notes=note,
                )

    return ExtractedField(
        field_key="manufacturer_details",
        label="Manufacturer / Packer Details",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No manufacturer, packer, or marketer declaration detected in OCR text.",
    )


def _extract_customer_care(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    care_anchor = re.compile(
        r"(?:Customer\s*Care|Consumer\s*Care|Feedback|Complaints|Helpline|Toll\s*Free|Email\s*:)",
        re.IGNORECASE,
    )
    email_pattern = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    phone_pattern = re.compile(
        r"(?:\+91[\s\-]?\d{10}|1800[\s\-]?\d{3,4}[\s\-]?\d{3,4}|\b0\d{2,4}[\s\-]\d{6,8}\b|(?:Ph|Tel|Call)\s*[:.\-]?\s*\+?[\d\s\-]{8,15})",
        re.IGNORECASE,
    )

    matched_lines: List[LineGroup] = []
    for idx, line in enumerate(all_lines):
        if care_anchor.search(line.text) or email_pattern.search(line.text):
            matched_lines.append(line)
            if care_anchor.search(line.text) and idx + 1 < len(all_lines) and all_lines[idx + 1].file_id == line.file_id:
                nxt = all_lines[idx + 1]
                if email_pattern.search(nxt.text) or phone_pattern.search(nxt.text):
                    matched_lines.append(nxt)
            break

    if not matched_lines:
        for line in all_lines:
            if re.search(r"\b(?:fssai|lic\.?\s*no|batch|lot)\b", line.text, re.IGNORECASE):
                continue
            if phone_pattern.search(line.text):
                matched_lines.append(line)
                break

    if not matched_lines:
        return ExtractedField(
            field_key="customer_care",
            label="Customer Care Details",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
            notes="No customer care phone, email, or grievance contact detected in OCR text.",
        )

    combined = " | ".join(ln.text for ln in matched_lines)
    conf = round(min(ln.confidence for ln in matched_lines), 4)
    has_contact_channel = bool(email_pattern.search(combined) or phone_pattern.search(combined))
    status = _confidence_status(combined, conf, low_conf_threshold, force_uncertain=not has_contact_channel)
    note = None if has_contact_channel else "Customer care label detected without clear phone or email channel."
    evidence: List[FieldEvidence] = []
    for ln in matched_lines:
        evidence.extend(_to_evidence(ln))
    return ExtractedField(
        field_key="customer_care",
        label="Customer Care Details",
        value=combined,
        normalized_value=combined,
        status=status,
        confidence=conf,
        evidence=evidence[:6],
        notes=note,
    )


def _extract_ingredients(
    lines_by_image: Dict[str, List[LineGroup]],
    low_conf_threshold: float,
) -> ExtractedField:
    ing_anchor = re.compile(r"\bIngredients?\b\s*[:.\-]?\s*(.*)", re.IGNORECASE)
    for image_lines in lines_by_image.values():
        for idx, line in enumerate(image_lines):
            m = ing_anchor.search(line.text)
            if m:
                collected = [line]
                for offset in range(1, 6):
                    if idx + offset >= len(image_lines):
                        break
                    nxt = image_lines[idx + offset]
                    lower = nxt.text.lower()
                    if any(kw in lower for kw in SECTION_STOP_KEYWORDS):
                        break
                    collected.append(nxt)
                combined = " ".join(ln.text for ln in collected)
                cleaned = re.sub(r"^\s*Ingredients?\s*[:.\-]?\s*", "", combined, flags=re.IGNORECASE).strip()
                conf = round(min(ln.confidence for ln in collected), 4)
                force_uncertain = len(cleaned) < 4
                status = _confidence_status(combined, conf, low_conf_threshold, force_uncertain=force_uncertain)
                evidence: List[FieldEvidence] = []
                for ln in collected:
                    evidence.extend(_to_evidence(ln))
                return ExtractedField(
                    field_key="ingredients",
                    label="Ingredients",
                    value=combined,
                    normalized_value=cleaned if cleaned else None,
                    status=status,
                    confidence=conf,
                    evidence=evidence[:6],
                    notes=None if not force_uncertain else "Ingredients header detected with incomplete list content.",
                )

    return ExtractedField(
        field_key="ingredients",
        label="Ingredients",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No ingredients declaration detected in OCR text.",
    )


def _extract_allergen_declarations(all_lines: List[LineGroup], low_conf_threshold: float) -> ExtractedField:
    allergen_anchor = re.compile(
        r"(?:Allergen\s*(?:Info(?:rmation)?|Advice|Declaration)?|Allergy\s*(?:Advice|Information)|May\s*Contain|Contains\s*[:.\-]\s*(?:.*(?:milk|wheat|gluten|soy|soya|peanut|nut|almond|cashew|egg|fish|sesame|mustard|sulphite).*))",
        re.IGNORECASE,
    )
    for line in all_lines:
        if allergen_anchor.search(line.text):
            status = _confidence_status(line.text, line.confidence, low_conf_threshold)
            return ExtractedField(
                field_key="allergen_declarations",
                label="Allergen Declarations",
                value=line.text,
                normalized_value=line.text,
                status=status,
                confidence=line.confidence,
                evidence=_to_evidence(line),
                notes=None,
            )

    return ExtractedField(
        field_key="allergen_declarations",
        label="Allergen Declarations",
        value=None,
        normalized_value=None,
        status="not_detected",
        confidence=None,
        evidence=[],
        notes="No explicit allergen callout detected in OCR text.",
    )


def _extract_nutritional_information(
    lines_by_image: Dict[str, List[LineGroup]],
    low_conf_threshold: float,
) -> ExtractedField:
    header_anchor = re.compile(r"(?:Nutrition(?:al)?\s*(?:Facts|Information)|Nutrition\s*Panel)", re.IGNORECASE)
    nutrient_row = re.compile(
        r"\b(?:Energy|Calories|Protein|Carbohydrate|Total\s*Sugars?|Added\s*Sugars?|Total\s*Fat|Saturated\s*Fat|Trans\s*Fat|Cholesterol|Sodium)\b",
        re.IGNORECASE,
    )

    matched_lines: List[LineGroup] = []
    for image_lines in lines_by_image.values():
        for line in image_lines:
            if header_anchor.search(line.text) or nutrient_row.search(line.text):
                matched_lines.append(line)

    if not matched_lines:
        return ExtractedField(
            field_key="nutritional_information",
            label="Nutritional Information",
            value=None,
            normalized_value=None,
            status="not_detected",
            confidence=None,
            evidence=[],
            notes="No nutritional information table or nutrient rows detected in OCR text.",
        )

    combined = " | ".join(ln.text for ln in matched_lines[:8])
    conf = round(min(ln.confidence for ln in matched_lines[:8]), 4)
    has_numeric_nutrient = bool(re.search(r"\d+(?:[.,]\d+)?\s*(?:kcal|kj|g|mg|%)", combined, re.IGNORECASE))
    status = _confidence_status(combined, conf, low_conf_threshold, force_uncertain=not has_numeric_nutrient)
    evidence: List[FieldEvidence] = []
    for ln in matched_lines[:6]:
        evidence.extend(_to_evidence(ln))
    note = f"{len(matched_lines)} nutrition-related line(s) captured."
    if not has_numeric_nutrient:
        note = "Nutrition header/terms found without numeric nutrient values; verify nutrition panel framing."
    return ExtractedField(
        field_key="nutritional_information",
        label="Nutritional Information",
        value=combined,
        normalized_value=combined,
        status=status,
        confidence=conf,
        evidence=evidence[:6],
        notes=note,
    )


class ExtractionService:
    @staticmethod
    def extract_fields(images: List[OCRImageResult], low_conf_threshold: float = 0.70) -> List[ExtractedField]:
        lines_by_image: Dict[str, List[LineGroup]] = {
            img.file_id: _group_image_lines(img) for img in images
        }
        all_lines: List[LineGroup] = []
        for img in images:
            all_lines.extend(lines_by_image[img.file_id])

        return [
            _extract_product_name(images, lines_by_image, low_conf_threshold),
            _extract_mrp(all_lines, low_conf_threshold),
            _extract_net_quantity(all_lines, low_conf_threshold),
            _extract_manufacturing_date(all_lines, low_conf_threshold),
            _extract_expiry_date(all_lines, low_conf_threshold),
            _extract_batch_number(all_lines, low_conf_threshold),
            _extract_fssai_license(all_lines, low_conf_threshold),
            _extract_manufacturer_details(lines_by_image, low_conf_threshold),
            _extract_customer_care(all_lines, low_conf_threshold),
            _extract_ingredients(lines_by_image, low_conf_threshold),
            _extract_allergen_declarations(all_lines, low_conf_threshold),
            _extract_nutritional_information(lines_by_image, low_conf_threshold),
        ]
