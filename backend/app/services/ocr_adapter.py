"""Subprocess adapter between FastAPI and the Python 3.12 PaddleOCR CPU worker.

Running inference in a short-lived subprocess isolates PaddlePaddle binary dependencies
from newer Python hosts and releases C++ inference memory cleanly between inspections.
"""

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast
from fastapi import HTTPException, status
from app.core.config import OCRSettings, get_ocr_settings
from app.schemas.inspection import (
    OCREnvironmentStatus,
    OCRImageResult,
    OCRModelInfo,
    OCRTextRegion,
    UploadedFileMetadata,
)


class OCRAdapter:
    @staticmethod
    def check_status(settings: Optional[OCRSettings] = None) -> OCREnvironmentStatus:
        cfg = settings or get_ocr_settings()
        python_path = Path(cfg.ocr_python)
        custom_available = cfg.is_custom_model_available()

        if not python_path.exists():
            return OCREnvironmentStatus(
                available=False,
                python_executable=cfg.ocr_python,
                default_detector_mode=cfg.detector_mode,
                pretrained_det_model=cfg.pretrained_det_model_name,
                pretrained_rec_model=cfg.pretrained_rec_model_name,
                custom_det_model_dir=str(cfg.custom_det_model_dir),
                custom_model_available=custom_available,
                device=cfg.device,
                error=f"Isolated Python 3.12 OCR executable not found at '{cfg.ocr_python}'.",
            )

        if not cfg.ocr_worker_script.exists():
            return OCREnvironmentStatus(
                available=False,
                python_executable=cfg.ocr_python,
                default_detector_mode=cfg.detector_mode,
                pretrained_det_model=cfg.pretrained_det_model_name,
                pretrained_rec_model=cfg.pretrained_rec_model_name,
                custom_det_model_dir=str(cfg.custom_det_model_dir),
                custom_model_available=custom_available,
                device=cfg.device,
                error=f"OCR worker script missing at '{cfg.ocr_worker_script}'.",
            )

        try:
            proc = subprocess.run(
                [cfg.ocr_python, str(cfg.ocr_worker_script), "--status"],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        except Exception as exc:
            return OCREnvironmentStatus(
                available=False,
                python_executable=cfg.ocr_python,
                default_detector_mode=cfg.detector_mode,
                pretrained_det_model=cfg.pretrained_det_model_name,
                pretrained_rec_model=cfg.pretrained_rec_model_name,
                custom_det_model_dir=str(cfg.custom_det_model_dir),
                custom_model_available=custom_available,
                device=cfg.device,
                error=f"Failed to probe OCR environment: {exc}",
            )

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "Unknown OCR status error").strip()
            return OCREnvironmentStatus(
                available=False,
                python_executable=cfg.ocr_python,
                default_detector_mode=cfg.detector_mode,
                pretrained_det_model=cfg.pretrained_det_model_name,
                pretrained_rec_model=cfg.pretrained_rec_model_name,
                custom_det_model_dir=str(cfg.custom_det_model_dir),
                custom_model_available=custom_available,
                device=cfg.device,
                error=detail,
            )

        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return OCREnvironmentStatus(
                available=False,
                python_executable=cfg.ocr_python,
                default_detector_mode=cfg.detector_mode,
                pretrained_det_model=cfg.pretrained_det_model_name,
                pretrained_rec_model=cfg.pretrained_rec_model_name,
                custom_det_model_dir=str(cfg.custom_det_model_dir),
                custom_model_available=custom_available,
                device=cfg.device,
                error=f"Malformed OCR status output: {exc}",
            )

        return OCREnvironmentStatus(
            available=bool(data.get("ok", False)),
            python_executable=cfg.ocr_python,
            python_version=data.get("python_version"),
            paddlepaddle_version=data.get("paddlepaddle_version"),
            paddleocr_version=data.get("paddleocr_version"),
            default_detector_mode=cfg.detector_mode,
            pretrained_det_model=cfg.pretrained_det_model_name,
            pretrained_rec_model=cfg.pretrained_rec_model_name,
            custom_det_model_dir=str(cfg.custom_det_model_dir),
            custom_model_available=custom_available,
            device=cfg.device,
            error=data.get("error"),
        )

    @staticmethod
    def _execute_worker_sync(
        payload: Dict[str, object],
        cfg: OCRSettings,
    ) -> Dict[str, object]:
        proc = subprocess.run(
            [cfg.ocr_python, str(cfg.ocr_worker_script), "--analyze"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=cfg.ocr_timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "OCR worker exited with non-zero status.").strip()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"OCR inference process failed: {err_msg}",
            )

        stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not stdout_lines:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="OCR inference worker produced no output.",
            )

        try:
            result = json.loads(stdout_lines[-1])
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"OCR inference worker returned invalid JSON: {exc}",
            ) from exc

        if not result.get("ok"):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result.get("error", "OCR worker reported an unspecified failure."),
            )
        return result

    @staticmethod
    async def run_ocr(
        files: List[UploadedFileMetadata],
        storage_dir: Path,
        detector_mode: Optional[str] = None,
        settings: Optional[OCRSettings] = None,
    ) -> Tuple[OCRModelInfo, List[OCRImageResult]]:
        cfg = settings or get_ocr_settings()
        try:
            resolved_mode = cfg.resolve_detector_mode(detector_mode)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if not Path(cfg.ocr_python).exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"OCR Python 3.12 runtime is not configured at '{cfg.ocr_python}'.",
            )

        if not cfg.ocr_worker_script.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"OCR worker script not found at '{cfg.ocr_worker_script}'.",
            )

        det_model_dir: Optional[str] = None
        det_model_name = cfg.pretrained_det_model_name
        if resolved_mode == "custom":
            if not cfg.is_custom_model_available():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Custom detector mode requested, but exported inference model files were not found in "
                        f"'{cfg.custom_det_model_dir}' (expected inference.pdmodel/inference.json and inference.pdiparams)."
                    ),
                )
            det_model_dir = str(cfg.custom_det_model_dir)
            det_model_name = cfg.custom_det_model_name

        images_payload = []
        for item in files:
            img_path = storage_dir / item.stored_filename
            if not img_path.exists():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Uploaded image '{item.original_filename}' is missing from storage.",
                )
            images_payload.append(
                {
                    "file_id": item.file_id,
                    "original_filename": item.original_filename,
                    "stored_filename": item.stored_filename,
                    "image_path": str(img_path),
                }
            )

        payload: Dict[str, object] = {
            "detector_mode": resolved_mode,
            "detector_model_name": det_model_name,
            "detector_model_dir": det_model_dir,
            "recognizer_model_name": cfg.pretrained_rec_model_name,
            "device": cfg.device,
            "images": images_payload,
        }

        try:
            raw_result = await asyncio.to_thread(OCRAdapter._execute_worker_sync, payload, cfg)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"OCR inference exceeded timeout of {cfg.ocr_timeout_seconds} seconds.",
            ) from exc

        raw_model = raw_result.get("model_info", {})
        if not isinstance(raw_model, dict):
            raw_model = {}

        model_info = OCRModelInfo(
            detector_mode=resolved_mode,
            detector_model_name=str(raw_model.get("detector_model_name", det_model_name)),
            detector_model_path=raw_model.get("detector_model_path"),
            recognizer_model_name=str(raw_model.get("recognizer_model_name", cfg.pretrained_rec_model_name)),
            device=str(raw_model.get("device", cfg.device)),
            ocr_python_version=raw_model.get("ocr_python_version"),
        )

        image_results: List[OCRImageResult] = []
        raw_images = cast(List[Dict[str, Any]], raw_result.get("images", []))
        for raw_img in raw_images:
            regions = [
                OCRTextRegion(
                    region_id=str(r["region_id"]),
                    text=str(r["text"]),
                    confidence=float(r["confidence"]),
                    polygon=[[float(pt[0]), float(pt[1])] for pt in r["polygon"]],
                    bbox=[float(v) for v in r["bbox"]],
                )
                for r in raw_img.get("text_regions", [])
            ]
            image_results.append(
                OCRImageResult(
                    file_id=str(raw_img["file_id"]),
                    original_filename=str(raw_img["original_filename"]),
                    stored_filename=str(raw_img["stored_filename"]),
                    image_width=int(raw_img["image_width"]),
                    image_height=int(raw_img["image_height"]),
                    exif_corrected=bool(raw_img.get("exif_corrected", False)),
                    preprocessing_applied=[str(p) for p in raw_img.get("preprocessing_applied", [])],
                    text_regions=regions,
                    full_text=str(raw_img.get("full_text", "")),
                    mean_confidence=raw_img.get("mean_confidence"),
                    region_count=len(regions),
                    processing_time_ms=float(raw_img.get("processing_time_ms", 0.0)),
                )
            )

        return model_info, image_results
