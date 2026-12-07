from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class UploadedFileMetadata(BaseModel):
    file_id: str
    original_filename: str
    stored_filename: str
    content_type: str
    size_bytes: int
    width: int
    height: int


class InspectionUploadResponse(BaseModel):
    inspection_id: str
    status: str
    message: str
    uploaded_at: str
    total_files: int
    files: List[UploadedFileMetadata]


class OCRTextRegion(BaseModel):
    region_id: str
    text: str
    confidence: float
    polygon: List[List[float]]
    bbox: List[float]


class OCRImageResult(BaseModel):
    file_id: str
    original_filename: str
    stored_filename: str
    image_width: int
    image_height: int
    exif_corrected: bool
    preprocessing_applied: List[str]
    text_regions: List[OCRTextRegion]
    full_text: str
    mean_confidence: Optional[float] = None
    region_count: int
    processing_time_ms: float


class FieldEvidence(BaseModel):
    file_id: str
    original_filename: str
    text: str
    polygon: List[List[float]]
    ocr_confidence: float


class ExtractedField(BaseModel):
    field_key: str
    label: str
    value: Optional[str] = None
    normalized_value: Optional[str] = None
    status: Literal["extracted", "uncertain", "not_detected"]
    confidence: Optional[float] = None
    evidence: List[FieldEvidence] = Field(default_factory=list)
    notes: Optional[str] = None


ComplianceStatus = Literal[
    "Detected",
    "Potential issue",
    "Not detected",
    "Requires manual verification",
    "Not applicable",
]


class ComplianceRuleResult(BaseModel):
    rule_id: str
    field_key: str
    title: str
    status: ComplianceStatus
    severity: Literal["high", "medium", "low", "info"]
    regulatory_source: str
    applicability: str
    finding: str
    evidence: List[FieldEvidence] = Field(default_factory=list)


class ComplianceSummary(BaseModel):
    detected_count: int
    potential_issue_count: int
    not_detected_count: int
    manual_verification_count: int
    not_applicable_count: int
    overall_guidance: str
    disclaimer: str


class OCRModelInfo(BaseModel):
    detector_mode: Literal["pretrained", "custom"]
    detector_model_name: str
    detector_model_path: Optional[str] = None
    recognizer_model_name: str
    device: str
    ocr_python_version: Optional[str] = None


class InspectionAnalysisRequest(BaseModel):
    detector_mode: Optional[Literal["pretrained", "custom"]] = None


class InspectionAnalysisResponse(BaseModel):
    inspection_id: str
    status: str
    analyzed_at: str
    model_info: OCRModelInfo
    total_images: int
    total_regions_detected: int
    mean_ocr_confidence: Optional[float] = None
    images: List[OCRImageResult]
    extracted_fields: List[ExtractedField]
    compliance_summary: ComplianceSummary
    compliance_results: List[ComplianceRuleResult]
    warnings: List[str] = Field(default_factory=list)


class OCREnvironmentStatus(BaseModel):
    available: bool
    python_executable: str
    python_version: Optional[str] = None
    paddlepaddle_version: Optional[str] = None
    paddleocr_version: Optional[str] = None
    default_detector_mode: str
    pretrained_det_model: str
    pretrained_rec_model: str
    custom_det_model_dir: str
    custom_model_available: bool
    device: str
    error: Optional[str] = None


class InspectionDetailResponse(BaseModel):
    inspection_id: str
    status: str
    uploaded_at: str
    total_files: int
    files: List[UploadedFileMetadata]
    analysis: Optional[InspectionAnalysisResponse] = None
    analysis_by_mode: Dict[str, InspectionAnalysisResponse] = Field(default_factory=dict)
