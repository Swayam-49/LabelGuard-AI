export interface UploadedFileMetadata {
  file_id: string
  original_filename: string
  stored_filename: string
  content_type: string
  size_bytes: number
  width: number
  height: number
}

export interface InspectionUploadResponse {
  inspection_id: string
  status: string
  message: string
  uploaded_at: string
  total_files: number
  files: UploadedFileMetadata[]
}

export interface OCRTextRegion {
  region_id: string
  text: string
  confidence: number
  polygon: number[][]
  bbox: number[]
}

export interface OCRImageResult {
  file_id: string
  original_filename: string
  stored_filename: string
  image_width: number
  image_height: number
  exif_corrected: boolean
  preprocessing_applied: string[]
  text_regions: OCRTextRegion[]
  full_text: string
  mean_confidence: number | null
  region_count: number
  processing_time_ms: number
}

export interface FieldEvidence {
  file_id: string
  original_filename: string
  text: string
  polygon: number[][]
  ocr_confidence: number
}

export interface ExtractedField {
  field_key: string
  label: string
  value: string | null
  normalized_value: string | null
  status: 'extracted' | 'uncertain' | 'not_detected'
  confidence: number | null
  evidence: FieldEvidence[]
  notes: string | null
}

export type ComplianceStatus =
  | 'Detected'
  | 'Potential issue'
  | 'Not detected'
  | 'Requires manual verification'
  | 'Not applicable'

export interface ComplianceRuleResult {
  rule_id: string
  field_key: string
  title: string
  status: ComplianceStatus
  severity: 'high' | 'medium' | 'low' | 'info'
  regulatory_source: string
  applicability: string
  finding: string
  evidence: FieldEvidence[]
}

export interface ComplianceSummary {
  detected_count: number
  potential_issue_count: number
  not_detected_count: number
  manual_verification_count: number
  not_applicable_count: number
  overall_guidance: string
  disclaimer: string
}

export interface OCRModelInfo {
  detector_mode: 'pretrained' | 'custom'
  detector_model_name: string
  detector_model_path: string | null
  recognizer_model_name: string
  device: string
  ocr_python_version: string | null
}

export interface InspectionAnalysisResponse {
  inspection_id: string
  status: string
  analyzed_at: string
  model_info: OCRModelInfo
  total_images: number
  total_regions_detected: number
  mean_ocr_confidence: number | null
  images: OCRImageResult[]
  extracted_fields: ExtractedField[]
  compliance_summary: ComplianceSummary
  compliance_results: ComplianceRuleResult[]
  warnings: string[]
}

export interface OCREnvironmentStatus {
  available: boolean
  python_executable: string
  python_version: string | null
  paddlepaddle_version: string | null
  paddleocr_version: string | null
  default_detector_mode: string
  pretrained_det_model: string
  pretrained_rec_model: string
  custom_det_model_dir: string
  custom_model_available: boolean
  device: string
  error: string | null
}

export interface StagedFile {
  id: string
  file: File
  previewUrl: string
  sizeFormatted: string
}

export interface RejectedFileError {
  id: string
  filename: string
  sizeFormatted: string
  reason: string
}
