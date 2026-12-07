"""Application configuration and environment path resolution for LabelGuard AI.

Resolves detector modes, isolated Python 3.12 OCR worker paths, and CORS origins
for portable local execution across Windows, macOS, and Linux.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, cast

DetectorMode = Literal["pretrained", "custom"]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent.parent


def _default_ocr_python() -> str:
    # Prefer the dedicated Python 3.12 OCR environment so PaddlePaddle dependencies stay
    # isolated from newer host backend interpreters (e.g., Python 3.14).
    root = _project_root()
    win_candidate = root / ".venv-ocr" / "Scripts" / "python.exe"
    if win_candidate.exists():
        return str(win_candidate)
    posix_candidate = root / ".venv-ocr" / "bin" / "python"
    if posix_candidate.exists():
        return str(posix_candidate)
    return str(win_candidate)


def _custom_dir_ready(model_dir: Path) -> bool:
    # PaddleOCR 3.x static exports contain either inference.json (PIR) or inference.pdmodel
    # paired with inference.pdiparams weights.
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    has_pdmodel = (model_dir / "inference.pdmodel").exists()
    has_json = (model_dir / "inference.json").exists()
    has_pdiparams = (model_dir / "inference.pdiparams").exists()
    return (has_pdmodel or has_json) and has_pdiparams


def get_cors_origins() -> List[str]:
    raw = os.getenv("LABELGUARD_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return ["http://localhost:5173", "http://127.0.0.1:5173"]


@dataclass(frozen=True)
class OCRSettings:
    """Immutable runtime settings for the subprocess PaddleOCR inference worker."""

    ocr_python: str
    ocr_worker_script: Path
    detector_mode: DetectorMode
    pretrained_det_model_name: str
    pretrained_rec_model_name: str
    custom_det_model_dir: Path
    custom_det_model_name: str
    device: str
    low_confidence_threshold: float
    ocr_timeout_seconds: int

    def is_custom_model_available(self) -> bool:
        return _custom_dir_ready(self.custom_det_model_dir)

    def resolve_detector_mode(self, requested_mode: Optional[str]) -> DetectorMode:
        mode = (requested_mode or self.detector_mode).strip().lower()
        if mode not in ("pretrained", "custom"):
            raise ValueError(f"Unsupported detector mode '{mode}'. Expected 'pretrained' or 'custom'.")
        return cast(DetectorMode, mode)


def get_ocr_settings() -> OCRSettings:
    """Build OCR settings dynamically so environment overrides take effect immediately."""
    root = _project_root()
    backend_dir = root / "backend"
    custom_dir_raw = os.getenv(
        "LABELGUARD_CUSTOM_DET_MODEL_DIR",
        str(root / "models" / "custom_ppocrv5_mobile_det"),
    )
    custom_dir = Path(custom_dir_raw)

    # Default to fine-tuned custom weights when available unless explicitly overridden.
    env_mode_raw = os.getenv("LABELGUARD_DETECTOR_MODE", "").strip().lower()
    if env_mode_raw in ("pretrained", "custom"):
        detector_mode: DetectorMode = cast(DetectorMode, env_mode_raw)
    else:
        detector_mode = "custom" if _custom_dir_ready(custom_dir) else "pretrained"

    ocr_python_raw = os.getenv("LABELGUARD_OCR_PYTHON", "").strip()
    ocr_python = ocr_python_raw if ocr_python_raw else _default_ocr_python()
    return OCRSettings(
        ocr_python=ocr_python,
        ocr_worker_script=backend_dir / "ocr_worker" / "run_ocr.py",
        detector_mode=detector_mode,
        pretrained_det_model_name=os.getenv("LABELGUARD_PRETRAINED_DET_MODEL", "PP-OCRv5_mobile_det"),
        pretrained_rec_model_name=os.getenv("LABELGUARD_PRETRAINED_REC_MODEL", "PP-OCRv5_mobile_rec"),
        custom_det_model_dir=custom_dir,
        custom_det_model_name=os.getenv("LABELGUARD_CUSTOM_DET_MODEL_NAME", "PP-OCRv5_mobile_det"),
        device=os.getenv("LABELGUARD_OCR_DEVICE", "cpu"),
        low_confidence_threshold=float(os.getenv("LABELGUARD_LOW_CONF_THRESHOLD", "0.70")),
        ocr_timeout_seconds=int(os.getenv("LABELGUARD_OCR_TIMEOUT_SECONDS", "180")),
    )
