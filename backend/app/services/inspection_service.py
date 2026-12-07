"""Orchestrates packaging photograph uploads, EXIF-safe retrieval, OCR analysis, and PDF reporting."""

import io
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps
from app.core.config import OCRSettings, get_ocr_settings
from app.schemas.inspection import (
    InspectionAnalysisResponse,
    InspectionDetailResponse,
    InspectionUploadResponse,
    UploadedFileMetadata,
)
from app.services.compliance_service import ComplianceService
from app.services.extraction_service import ExtractionService
from app.services.ocr_adapter import OCRAdapter
from app.services.pdf_report_service import PDFReportService

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024

STORAGE_DIR = Path(__file__).resolve().parent.parent.parent / "storage" / "uploads"
INSPECTIONS_DIR = Path(__file__).resolve().parent.parent.parent / "storage" / "inspections"


class InspectionService:
    @staticmethod
    def _record_path(inspection_id: str) -> Path:
        safe_id = Path(inspection_id).name
        if safe_id != inspection_id or not safe_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid inspection ID.")
        return INSPECTIONS_DIR / f"{safe_id}.json"

    @staticmethod
    def _save_record(record: InspectionDetailResponse) -> None:
        INSPECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        target = InspectionService._record_path(record.inspection_id)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(record.model_dump_json(indent=2))

    @staticmethod
    def get_inspection(inspection_id: str) -> InspectionDetailResponse:
        target = InspectionService._record_path(inspection_id)
        if not target.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Inspection '{inspection_id}' was not found.",
            )
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return InspectionDetailResponse.model_validate(data)

    @staticmethod
    def get_normalized_image_bytes(inspection_id: str, file_id: str) -> Tuple[bytes, str]:
        record = InspectionService.get_inspection(inspection_id)
        matched: Optional[UploadedFileMetadata] = next(
            (f for f in record.files if f.file_id == file_id),
            None,
        )
        if matched is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image file '{file_id}' was not found in inspection '{inspection_id}'.",
            )

        file_path = STORAGE_DIR / matched.stored_filename
        if not file_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Stored image '{matched.stored_filename}' is missing from disk.",
            )

        with Image.open(file_path) as img:
            transposed = ImageOps.exif_transpose(img)
            buf = io.BytesIO()
            fmt = (img.format or "PNG").upper()
            if fmt == "JPEG" and transposed.mode in ("RGBA", "P"):
                transposed = transposed.convert("RGB")
            transposed.save(buf, format=fmt)
            media_type = matched.content_type or "image/jpeg"
            return buf.getvalue(), media_type

    @staticmethod
    async def process_uploads(files: List[UploadFile]) -> InspectionUploadResponse:
        if not files or len(files) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No files were provided for upload.",
            )

        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        INSPECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        inspection_id = str(uuid.uuid4())
        uploaded_records: List[UploadedFileMetadata] = []

        validated_files = []
        for file in files:
            orig_name = file.filename or "unknown"
            ext = os.path.splitext(orig_name)[1].lower()

            if ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported file extension '{ext}' for file '{orig_name}'. Allowed extensions: JPG, JPEG, PNG, WEBP.",
                )

            if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported content type '{file.content_type}' for file '{orig_name}'. Allowed MIME types: image/jpeg, image/png, image/webp.",
                )

            content = await file.read()
            size = len(content)

            if size == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"File '{orig_name}' is empty.",
                )

            if size > MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"File '{orig_name}' exceeds maximum allowed size of 10MB ({size} bytes).",
                )

            try:
                verify_img = Image.open(io.BytesIO(content))
                verify_img.verify()

                open_img = Image.open(io.BytesIO(content))
                transposed_img = ImageOps.exif_transpose(open_img)
                width, height = transposed_img.size
                img_format = (open_img.format or "").upper()

                if img_format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid image format '{img_format}' for file '{orig_name}'.",
                    )
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"File '{orig_name}' contains corrupted or unreadable image content.",
                )

            validated_files.append((file, orig_name, ext, content, size, width, height))

        for file, orig_name, ext, content, size, width, height in validated_files:
            file_id = str(uuid.uuid4())
            stored_name = f"{file_id}{ext}"
            target_path = STORAGE_DIR / stored_name

            with open(target_path, "wb") as fh:
                fh.write(content)

            uploaded_records.append(
                UploadedFileMetadata(
                    file_id=file_id,
                    original_filename=orig_name,
                    stored_filename=stored_name,
                    content_type=file.content_type or "image/jpeg",
                    size_bytes=size,
                    width=width,
                    height=height,
                )
            )

        uploaded_at = datetime.now(timezone.utc).isoformat()
        detail_record = InspectionDetailResponse(
            inspection_id=inspection_id,
            status="uploaded",
            uploaded_at=uploaded_at,
            total_files=len(uploaded_records),
            files=uploaded_records,
            analysis=None,
            analysis_by_mode={},
        )
        InspectionService._save_record(detail_record)

        return InspectionUploadResponse(
            inspection_id=inspection_id,
            status="uploaded",
            message="Images uploaded and validated successfully. Ready for inspection analysis.",
            uploaded_at=uploaded_at,
            total_files=len(uploaded_records),
            files=uploaded_records,
        )

    @staticmethod
    async def analyze_inspection(
        inspection_id: str,
        detector_mode: Optional[str] = None,
        settings: Optional[OCRSettings] = None,
    ) -> InspectionAnalysisResponse:
        cfg = settings or get_ocr_settings()
        record = InspectionService.get_inspection(inspection_id)
        if not record.files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot analyze an inspection with zero uploaded files.",
            )

        model_info, image_results = await OCRAdapter.run_ocr(
            files=record.files,
            storage_dir=STORAGE_DIR,
            detector_mode=detector_mode,
            settings=cfg,
        )

        all_confidences: List[float] = [
            region.confidence
            for img_res in image_results
            for region in img_res.text_regions
        ]
        total_regions = len(all_confidences)
        mean_ocr_confidence = (
            round(sum(all_confidences) / len(all_confidences), 4)
            if all_confidences
            else None
        )

        extracted_fields = ExtractionService.extract_fields(
            images=image_results,
            low_conf_threshold=cfg.low_confidence_threshold,
        )
        compliance_summary, compliance_results = ComplianceService.assess(
            extracted_fields=extracted_fields,
            low_conf_threshold=cfg.low_confidence_threshold,
        )

        warnings: List[str] = []
        if total_regions == 0:
            warnings.append(
                "No text regions were detected across the uploaded image(s). Ensure packaging labels are legible, well-lit, and in focus."
            )
        elif mean_ocr_confidence is not None and mean_ocr_confidence < cfg.low_confidence_threshold:
            warnings.append(
                f"Average OCR confidence ({mean_ocr_confidence:.2f}) is below the {cfg.low_confidence_threshold:.2f} reliability threshold; review highlighted detections manually."
            )

        if model_info.detector_mode == "pretrained":
            warnings.append(
                "Analysis executed with official pretrained PP-OCRv5 Mobile detector weights prior to packaging domain fine-tuning; recall on dense or curved labels may be limited."
            )

        analysis = InspectionAnalysisResponse(
            inspection_id=inspection_id,
            status="analyzed",
            analyzed_at=datetime.now(timezone.utc).isoformat(),
            model_info=model_info,
            total_images=len(image_results),
            total_regions_detected=total_regions,
            mean_ocr_confidence=mean_ocr_confidence,
            images=image_results,
            extracted_fields=extracted_fields,
            compliance_summary=compliance_summary,
            compliance_results=compliance_results,
            warnings=warnings,
        )

        updated_by_mode: Dict[str, InspectionAnalysisResponse] = dict(record.analysis_by_mode)
        updated_by_mode[model_info.detector_mode] = analysis
        updated_record = InspectionDetailResponse(
            inspection_id=record.inspection_id,
            status="analyzed",
            uploaded_at=record.uploaded_at,
            total_files=record.total_files,
            files=record.files,
            analysis=analysis,
            analysis_by_mode=updated_by_mode,
        )
        InspectionService._save_record(updated_record)
        return analysis

    @staticmethod
    def generate_report_pdf(
        inspection_id: str,
        detector_mode: Optional[str] = None,
    ) -> bytes:
        record = InspectionService.get_inspection(inspection_id)
        return PDFReportService.generate_inspection_pdf(
            record=record,
            storage_dir=STORAGE_DIR,
            detector_mode=detector_mode,
        )
