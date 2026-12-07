"""Isolated Python 3.12 PaddleOCR CPU worker invoked via stdin/stdout JSON.

Supports `--status` readiness probes and `--analyze` multi-image OCR inference using either
official pretrained weights or Colab-exported fine-tuned detector weights without fallback.
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from PIL import Image, ImageOps


def _to_bbox(polygon: List[List[float]]) -> List[float]:
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    return [
        round(min(xs), 2),
        round(min(ys), 2),
        round(max(xs), 2),
        round(max(ys), 2),
    ]


def _normalize_polygon(poly: Any) -> List[List[float]]:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]


def _load_and_preprocess(image_path: Path) -> Dict[str, Any]:
    preprocessing: List[str] = ["exif_orientation_check"]
    exif_corrected = False

    # Apply EXIF orientation first so returned polygons align identically with browser-rendered pixels.
    with Image.open(image_path) as raw_img:
        exif = raw_img.getexif()
        orientation = exif.get(274) if exif else None
        transposed = ImageOps.exif_transpose(raw_img)
        if orientation not in (None, 1):
            exif_corrected = True
            preprocessing.append("exif_transpose")
        if transposed.mode != "RGB":
            rgb_img = transposed.convert("RGB")
            preprocessing.append("rgb_conversion")
        else:
            rgb_img = transposed
        width, height = rgb_img.size
        rgb_array = np.array(rgb_img)

    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    contrast_std = float(np.std(gray))
    if contrast_std < 38.0:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        merged = cv2.merge((l_enhanced, a_ch, b_ch))
        bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        preprocessing.append("low_contrast_clahe")

    return {
        "image_bgr": bgr,
        "width": int(width),
        "height": int(height),
        "exif_corrected": exif_corrected,
        "preprocessing_applied": preprocessing,
    }


def _extract_predictions(raw_results: Any) -> List[Dict[str, Any]]:
    regions: List[Dict[str, Any]] = []
    if not raw_results:
        return regions

    for page in raw_results:
        data: Dict[str, Any]
        if isinstance(page, dict):
            data = page.get("res", page) if isinstance(page.get("res"), dict) else page
        elif hasattr(page, "json") and isinstance(page.json, dict):
            inner = page.json.get("res", page.json)
            data = inner if isinstance(inner, dict) else {}
        elif hasattr(page, "get"):
            data = dict(page)
        else:
            continue

        polys = data.get("rec_polys")
        if polys is None or len(polys) == 0:
            polys = data.get("dt_polys")
        if polys is None or len(polys) == 0:
            polys = data.get("rec_boxes", [])

        texts = data.get("rec_texts") or []
        scores = data.get("rec_scores") or []

        for idx, text in enumerate(texts):
            clean_text = str(text).strip()
            if not clean_text:
                continue
            conf = float(scores[idx]) if idx < len(scores) else 0.0
            if idx < len(polys):
                raw_poly = polys[idx]
                arr = np.asarray(raw_poly)
                if arr.ndim == 1 and arr.size == 4:
                    x1, y1, x2, y2 = [float(v) for v in arr]
                    polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                else:
                    polygon = _normalize_polygon(arr)
            else:
                polygon = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]

            regions.append(
                {
                    "region_id": f"r-{idx + 1}",
                    "text": clean_text,
                    "confidence": round(conf, 4),
                    "polygon": polygon,
                    "bbox": _to_bbox(polygon),
                }
            )
    return regions


def handle_status() -> int:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import paddle
            import paddleocr
        out = {
            "ok": True,
            "python_version": sys.version.split()[0],
            "paddlepaddle_version": getattr(paddle, "__version__", "unknown"),
            "paddleocr_version": getattr(paddleocr, "__version__", "unknown"),
        }
        print(json.dumps(out), flush=True)
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "python_version": sys.version.split()[0],
                    "error": str(exc),
                }
            ),
            flush=True,
        )
        return 0


def handle_analyze() -> int:
    raw_input = sys.stdin.read()
    if not raw_input.strip():
        print(json.dumps({"ok": False, "error": "Empty OCR request payload."}), flush=True)
        return 1

    try:
        request_data = json.loads(raw_input)
        detector_mode = str(request_data.get("detector_mode", "pretrained"))
        det_model_name = str(request_data.get("detector_model_name", "PP-OCRv5_mobile_det"))
        det_model_dir = request_data.get("detector_model_dir")
        rec_model_name = str(request_data.get("recognizer_model_name", "PP-OCRv5_mobile_rec"))
        device = str(request_data.get("device", "cpu"))
        images = request_data.get("images", [])

        with contextlib.redirect_stdout(sys.stderr):
            from paddleocr import PaddleOCR

            ocr_kwargs: Dict[str, Any] = {
                "text_detection_model_name": det_model_name,
                "text_recognition_model_name": rec_model_name,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": True,
                "device": device,
                "enable_mkldnn": False,
            }
            if detector_mode == "custom":
                if not det_model_dir or not Path(det_model_dir).exists():
                    raise RuntimeError(
                        f"Custom detector mode requires an existing exported model directory (got '{det_model_dir}')."
                    )
                ocr_kwargs["text_detection_model_dir"] = str(det_model_dir)

            ocr = PaddleOCR(**ocr_kwargs)

        image_outputs: List[Dict[str, Any]] = []
        for item in images:
            t0 = time.perf_counter()
            img_path = Path(item["image_path"])
            prep = _load_and_preprocess(img_path)

            with contextlib.redirect_stdout(sys.stderr):
                prediction = ocr.predict(prep["image_bgr"])

            regions = _extract_predictions(prediction)
            for idx, reg in enumerate(regions):
                reg["region_id"] = f"{item['file_id']}-r{idx + 1}"

            confs = [r["confidence"] for r in regions]
            mean_conf = round(sum(confs) / len(confs), 4) if confs else None
            full_text = "\n".join(r["text"] for r in regions)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            image_outputs.append(
                {
                    "file_id": item["file_id"],
                    "original_filename": item["original_filename"],
                    "stored_filename": item["stored_filename"],
                    "image_width": prep["width"],
                    "image_height": prep["height"],
                    "exif_corrected": prep["exif_corrected"],
                    "preprocessing_applied": prep["preprocessing_applied"],
                    "text_regions": regions,
                    "full_text": full_text,
                    "mean_confidence": mean_conf,
                    "processing_time_ms": elapsed_ms,
                }
            )

        response = {
            "ok": True,
            "model_info": {
                "detector_mode": detector_mode,
                "detector_model_name": det_model_name,
                "detector_model_path": det_model_dir,
                "recognizer_model_name": rec_model_name,
                "device": device,
                "ocr_python_version": sys.version.split()[0],
            },
            "images": image_outputs,
        }
        print(json.dumps(response), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.status:
        return handle_status()
    if args.analyze:
        return handle_analyze()
    print(json.dumps({"ok": False, "error": "Specify --status or --analyze."}), flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
