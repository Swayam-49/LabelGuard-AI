from typing import List, Optional
from fastapi import APIRouter, Body, File, Query, Response, UploadFile, status
from app.schemas.inspection import (
    InspectionAnalysisRequest,
    InspectionAnalysisResponse,
    InspectionDetailResponse,
    InspectionUploadResponse,
    OCREnvironmentStatus,
)
from app.services.inspection_service import InspectionService
from app.services.ocr_adapter import OCRAdapter

router = APIRouter()


@router.get("/ocr/status", response_model=OCREnvironmentStatus)
def get_ocr_status() -> OCREnvironmentStatus:
    return OCRAdapter.check_status()


@router.post("/upload", response_model=InspectionUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_inspection_images(files: List[UploadFile] = File(...)) -> InspectionUploadResponse:
    return await InspectionService.process_uploads(files)


@router.get("/{inspection_id}", response_model=InspectionDetailResponse)
def get_inspection_detail(inspection_id: str) -> InspectionDetailResponse:
    return InspectionService.get_inspection(inspection_id)


@router.post("/{inspection_id}/analyze", response_model=InspectionAnalysisResponse)
async def analyze_inspection(
    inspection_id: str,
    payload: Optional[InspectionAnalysisRequest] = Body(default=None),
) -> InspectionAnalysisResponse:
    detector_mode = payload.detector_mode if payload is not None else None
    return await InspectionService.analyze_inspection(
        inspection_id=inspection_id,
        detector_mode=detector_mode,
    )


@router.get("/{inspection_id}/files/{file_id}")
def get_inspection_image_file(inspection_id: str, file_id: str) -> Response:
    image_bytes, media_type = InspectionService.get_normalized_image_bytes(inspection_id, file_id)
    return Response(content=image_bytes, media_type=media_type)


@router.get("/{inspection_id}/report.pdf")
def download_inspection_report_pdf(
    inspection_id: str,
    detector_mode: Optional[str] = Query(default=None),
) -> Response:
    pdf_bytes = InspectionService.generate_report_pdf(
        inspection_id=inspection_id,
        detector_mode=detector_mode,
    )
    filename = f"labelguard-inspection-{inspection_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
