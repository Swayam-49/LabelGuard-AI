# LabelGuard AI

Deep learning packaging text detection and evidence-driven statutory declaration inspection system using fine-tuned `PP-OCRv5_mobile_det`, PaddleOCR, FastAPI, and React.

LabelGuard AI provides automated OCR text localization, recognition, statutory field extraction, and rule-based compliance screening assistance for packaged consumer goods. It does not constitute official legal certification or definitive FSSAI or Legal Metrology compliance verification.

---

## Problem Statement

Packaged food and consumer products distributed in India must display mandatory consumer and safety declarations under the **Food Safety and Standards (Labelling and Display) Regulations, 2020** (FSSAI) and the **Legal Metrology (Packaged Commodities) Rules, 2011**. On retail packages, these declarations appear across curved containers, glossy films, oblique folds, metallic surfaces, and compact multi-column nutritional tables. Generic scene-text detectors exhibit low recall on dense or distorted packaging layouts (`22.49%` validation recall for unmodified `PP-OCRv5_mobile_det`), dropping ingredients, expiry stamps, and quantity text required for automated inspection.

LabelGuard AI addresses this gap by fine-tuning a lightweight Differentiable Binarization text detector (`PP-OCRv5_mobile_det`) on real food-packaging imagery and linking localized text polygons directly to extracted regulatory declarations, evidence screening, and printable PDF reports.

---

## Application Screenshots

Genuine runtime browser UI screenshots are not yet included in this repository because automated headless Chrome DevTools capture could not attach to a browser remote-debugging port on the development host during verification. Visual inspection outputs for model predictions are provided under **Qualitative Prediction Comparisons** below.

---

## Key Features

- **Multi-Angle Single-Product Upload**: Accepts `.jpg`, `.jpeg`, `.png`, and `.webp` photographs (`<= 10 MB` per file) with MIME, size, and Pillow image-integrity validation.
- **Fine-Tuned Text Detection (`PP-OCRv5_mobile_det`)**: Defaults to custom Colab fine-tuned detector weights (`models/custom_ppocrv5_mobile_det/`) while retaining the official pretrained detector (`Standard`) for side-by-side comparison on any uploaded inspection.
- **Official Text Recognition (`PP-OCRv5_mobile_rec`)**: Executes real PaddleOCR recognition inside an isolated Python 3.12 CPU worker with EXIF orientation normalization and low-contrast CLAHE enhancement.
- **12-Field Statutory Declaration Extraction**: Groups spatial text polygons into reading lines with NFKC normalization to extract Product Name, MRP, Net Quantity, Manufacturing Date, Expiry / Best Before Date, Batch / Lot Number, 14-digit FSSAI License, Manufacturer / Packer / Importer details, Customer Care contact, Ingredients, Allergens, and Nutritional Information—preserving uncertainty and cross-image conflict flags.
- **Rule-Based Regulatory Screening**: Evaluates extracted declarations against deterministic FSSAI 2020 and Legal Metrology 2011 rules across five explicit states (`Detected`, `Potential issue`, `Not detected`, `Requires manual verification`, `Not applicable`) with source polygon provenance.
- **Interactive Polygon Evidence Workspace**: Light-mode React UI with pan/zoom image inspection (`100%–250%`), clickable SVG text overlays linked to extracted fields, and multi-image thumbnail switching.
- **Downloadable PDF Inspection Reports**: Exports inspection PDFs (`reportlab`) embedding EXIF-normalized product thumbnails with aligned detection polygons, declaration tables, findings, and legal scope disclaimers.

---

## System Architecture

```text
[ Multi-Angle Packaging Photographs (.jpg / .png / .webp) ]
                           |
                           v
[ FastAPI Upload & Validation Layer ]  (MIME, size <= 10 MB, Pillow verification, UUID storage)
                           |
                           v
[ Isolated Python 3.12 CPU OCR Worker ] (EXIF transpose, low-contrast CLAHE)
   |-- Text Detector:   PP-OCRv5_mobile_det (fine-tuned default or pretrained baseline)
   |-- Textline Orient: PP-LCNet_x1_0_textline_ori
   '-- Text Recognizer: PP-OCRv5_mobile_rec (official pretrained weights)
                           |
                           v
[ Regulatory Field Extraction Engine ]  (Reading-line grouping, regex + contextual guards, conflict detection)
                           |
                           v
[ Rule-Based Compliance Engine ]        (5 deterministic triage statuses with rule citations)
                           |
                           v
[ React Inspection Workspace & ReportLab PDF Export ]
```

---

## Deep-Learning Methodology

- **Detector Architecture**: PaddleOCR `PP-OCRv5_mobile_det` using Differentiable Binarization (`DB`) with `PPLCNetV3` (`scale: 0.75`) backbone, `RSEFPN` (`out_channels: 96`, `shortcut: true`) neck, and `DBHead` (`k: 50`, `fix_nan: true`).
- **Native Quadrilateral Annotations**: Trained directly on native 4-point clockwise quadrilateral polygons without converting annotations to axis-aligned or YOLO boxes.
- **Data Hygiene**: SHA-256 deduplication across all splits removed `4` cross-split leaking images and `5` intra-train duplicate copies via manifest files (`manifests/train_manifest_dedup.txt`) without altering original files.
- **Executed Fine-Tuning Hyperparameters** ([finetuned_validation_config.yml](evaluation/finetuned_validation_config.yml)):
  - **Epochs**: `3` (`eval_batch_step: [0, 2182]`, best checkpoint selected on validation `DetMetric` H-mean)
  - **Optimizer & Schedule**: `Adam` (`beta1: 0.9`, `beta2: 0.999`, `L2: 5.0e-05`), `Cosine` learning rate (`0.0001`, `warmup_epoch: 1`)
  - **Loss**: `DBLoss` (`DiceLoss`, `balance_loss: true`, `alpha: 5`, `beta: 10`, `ohem_ratio: 3`)
  - **Post-Processing**: `DBPostProcess` (`thresh: 0.3`, `box_thresh: 0.6`, `max_candidates: 1000`, `unclip_ratio: 1.5`)
  - **Augmentations**: `CopyPaste`, horizontal flip (`p=0.5`), affine rotation (`-10` to `+10` deg), resize (`[0.5, 3]`), random crop (`640x640`), Vatti shrinking (`shrink_ratio: 0.4`, `min_text_size: 8`).

---

## Dataset Description

- **Dataset**: Food Packaging OCR Dataset (Mendeley Data, Version 2)
- **URL**: https://data.mendeley.com/datasets/3cpx2fmn3r/2
- **DOI**: `10.17632/3cpx2fmn3r.2`
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Full Corpus Size**: `10,920` detection images (`280,757` quadrilateral text annotations) + `10,920` recognition crops (`~2.385 GiB` archive; excluded from Git).
- **Clean Splits Used**: `8,727` deduplicated training images, `1,092` validation images, and `1,092` strictly held-out test images.
- **Included Repository Samples**: `30` representative sample images (`10` train, `10` valid, `10` test), ground-truth polygon records, catalog CSV, and data dictionary are bundled in [dataset/sample_images/](dataset/sample_images/DATA_DICTIONARY.md) and documented in [dataset/README.md](dataset/README.md).

---

## Model Evaluation Results

Quantitative evaluations were executed in Google Colab (NVIDIA T4 GPU, `paddle 3.0.0-beta2`) using PaddleOCR's official `DetMetric` evaluator across the full `1,092`-image validation split and `1,092`-image held-out test split.

**Metric Scope Notice**: The Precision, Recall, H-mean, and FPS numbers below strictly measure **polygon text-region localization** (`DetMetric`) on the Food Packaging OCR Dataset. They do **not** measure end-to-end OCR transcription accuracy or legal compliance verification accuracy.

### Validation Split (`n = 1,092` Images)

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | 48.45% | 66.66% |
| Recall | 22.49% | 61.03% |
| H-mean | 30.72% | 63.72% |
| FPS | 9.06 | 9.29 |

### Held-Out Test Split (`n = 1,092` Unseen Images)

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | 48.88% | 63.68% |
| Recall | 23.85% | 59.79% |
| H-mean | 32.06% | 61.67% |
| FPS | 8.79 | 8.63 |

![Pretrained vs. Fine-Tuned Validation and Test Comparison](evaluation/figures/validation_vs_test_comparison.png)

![Fine-Tuning Gains and Runtime Throughput](evaluation/figures/metric_gains_and_throughput.png)

Full evaluation logs, raw JSONs, YAML configs, and experiment notes are preserved in [evaluation/RESULTS.md](evaluation/RESULTS.md) and [evaluation/metrics/final_comparison.json](evaluation/metrics/final_comparison.json).

---

## Qualitative Prediction Comparisons

Genuine CPU inference overlays comparing Ground Truth (`test_manifest.txt`), Pretrained Baseline (`PP-OCRv5_mobile_det`), and the Fine-Tuned Custom Model (`models/custom_ppocrv5_mobile_det/`) on four identical held-out test photographs:

![Qualitative Held-Out Test Prediction Comparison](evaluation/figures/pretrained_vs_finetuned_predictions.png)

| Held-Out Test Image | Packaging Geometry | Ground Truth Polygons | Pretrained Detected | Fine-Tuned Detected | Per-Sample Visualization |
|---|---|---:|---:|---:|---|
| `0002.jpg` | Curved cottage cheese tub | 26 | 14 | 28 | [test_0002_comparison.png](evaluation/visualizations/test_0002_comparison.png) |
| `0021.jpg` | Circular jar lid declarations | 46 | 21 | 29 | [test_0021_comparison.png](evaluation/visualizations/test_0021_comparison.png) |
| `0026.jpg` | Dense nutrition & ingredients lid | 135 | 9 | 36 | [test_0026_comparison.png](evaluation/visualizations/test_0026_comparison.png) |
| `0070.jpg` | Glossy bottle label (`EXIF` rotated) | 18 | 6 | 23 | [test_0070_comparison.png](evaluation/visualizations/test_0070_comparison.png) |

Additional CPU API latency and recognized-region comparison telemetry across `0002.jpg`, `0021.jpg`, `0026.jpg`, and `4123.jpg` is saved in [evaluation/detector_comparison.json](evaluation/detector_comparison.json).

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18.3, TypeScript 5.6, Vite 5.4, Custom Light-Mode CSS |
| **Backend API** | Python 3.10+ (tested 3.14.4), FastAPI 0.115+, Uvicorn, Pydantic 2.8+, Pillow, ReportLab 4.0+ |
| **OCR Runtime** | Isolated Python 3.12 (`.venv-ocr`), PaddlePaddle 3.x CPU, PaddleOCR 3.x (`PP-OCRv5_mobile_det`, `PP-OCRv5_mobile_rec`), OpenCV headless |
| **Training & Eval** | Google Colab NVIDIA T4 GPU, PaddlePaddle 3.0.0-beta2, official PaddleOCR (`dab3fe35`) |
| **Testing** | Pytest, HTTPX TestClient, pypdf, TypeScript (`tsc`), Vite build |

---

## Repository Structure

```text
LabelGuard-AI/
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI route handlers (health.py, inspections.py, router.py)
│   │   ├── core/                # config.py (detector modes, OCR worker path & CORS settings)
│   │   ├── rules/               # indian_packaging_rules.py (FSSAI 2020 & Legal Metrology 2011)
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   └── services/            # inspection, ocr_adapter, extraction, compliance, pdf_report
│   ├── ocr_worker/
│   │   ├── run_ocr.py           # Isolated Python 3.12 PaddleOCR CPU worker
│   │   └── requirements-ocr.txt # Python 3.12 PaddlePaddle & PaddleOCR dependencies
│   ├── storage/                 # Runtime upload & inspection directories (.gitkeep only in Git)
│   ├── tests/                   # 25 automated unit, API, extraction, compliance, PDF & OCR tests
│   └── requirements.txt         # FastAPI backend dependencies
├── dataset/
│   ├── sample_images/           # 30 representative JPGs, annotations JSONL, catalog CSV & data dictionary
│   └── README.md                # Full dataset attribution, schema, and preparation guide
├── docs/                        # dataset_audit.md, model_training_plan.md, PROJECT_STATUS.md, REFERENCES.md
├── evaluation/
│   ├── figures/                 # High-resolution PNG/SVG benchmark charts and prediction overlays
│   ├── metrics/                 # model_comparison_template.json and final_comparison.json
│   ├── visualizations/          # Individual 3-panel test overlays and prediction_summary.json
│   ├── baseline_metrics.json    # Colab pretrained validation metrics
│   ├── pretrained_test.json     # Pretrained held-out test metrics extracted from pretrained_test(1).log
│   ├── finetuned_validation.json# Fine-tuned validation metrics
│   ├── finetuned_test.json      # Fine-tuned held-out test metrics
│   └── RESULTS.md               # Experimental analysis and configuration record
├── frontend/
│   ├── src/                     # React components, API integration, TypeScript types & styling
│   ├── package.json
│   └── vite.config.ts
├── models/
│   └── custom_ppocrv5_mobile_det/  # Exported fine-tuned detector (~4.8 MB total: json, pdiparams, yml)
├── notebooks/                   # 01_dataset_inspection.ipynb, 02_model_training.ipynb
├── .env.example                 # Portable environment variable template (no credentials)
├── .gitignore
└── README.md
```

---

## Installation Instructions

### Prerequisites
- **Backend API Python**: `3.10+` (tested with `3.14.4`)
- **Isolated OCR Python**: `3.12` (required for `paddlepaddle>=3.0.0` and `paddleocr>=3.0.0` compatibility)
- **Frontend**: Node.js `18+` and npm `9+`

### Step 1: Clone Repository
```bash
git clone https://github.com/Swayam-49/LabelGuard-AI.git
cd LabelGuard-AI
```

### Step 2: Set Up Isolated Python 3.12 OCR Environment

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv-ocr
.\.venv-ocr\Scripts\python.exe -m pip install --upgrade pip
.\.venv-ocr\Scripts\python.exe -m pip install -r backend\ocr_worker\requirements-ocr.txt
.\.venv-ocr\Scripts\python.exe backend\ocr_worker\run_ocr.py --status
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv-ocr
./.venv-ocr/bin/python -m pip install --upgrade pip
./.venv-ocr/bin/python -m pip install -r backend/ocr_worker/requirements-ocr.txt
./.venv-ocr/bin/python backend/ocr_worker/run_ocr.py --status
```

### Step 3: Set Up FastAPI Backend Environment

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd ..
```

**macOS / Linux:**
```bash
cd backend
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
cd ..
```

### Step 4: Set Up Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

### Step 5: Environment Variables (Optional)
All defaults work out of the box for local development. Copy `.env.example` to `.env` only if overriding paths or settings (for example `VITE_API_URL`, `LABELGUARD_OCR_PYTHON`, `LABELGUARD_DETECTOR_MODE`, `LABELGUARD_CUSTOM_DET_MODEL_DIR`, `LABELGUARD_CORS_ORIGINS`, or `LABELGUARD_OCR_TIMEOUT_SECONDS`).

---

## Model Setup

### Fine-Tuned Custom Detector (Included)
Exported static inference weights (`~4.8 MB` total, well below GitHub's `100 MB` file limit) are already committed under `models/custom_ppocrv5_mobile_det/`:

| File | Size | SHA-256 |
|---|---:|---|
| `inference.json` | 230,373 bytes | `C5D7ECDD2A6F8992C2DC85991844F648432C150821615198D00BD115F8EBF2D3` |
| `inference.pdiparams` | 4,785,223 bytes | `21F3B179625B7ECE7B79BFE965AF01B207E976513210F458D1BE92803F2FEDB2` |
| `inference.yml` | 885 bytes | `12181207AA957B6B2F6D0EC304A63FFBBC3C3A9228463E4E27ED53A530489078` |

- When both `inference.json` (or `inference.pdmodel`) and `inference.pdiparams` exist in `models/custom_ppocrv5_mobile_det/`, the backend automatically defaults to `"custom"` mode while preserving `"pretrained"` (`Standard detector`) for side-by-side comparison.
- If `models/custom_ppocrv5_mobile_det/` is incomplete, `"custom"` requests fail with HTTP `400` rather than silently falling back to pretrained weights.

### Official Pretrained Models (Auto-Downloaded on First Run)
`PP-OCRv5_mobile_rec` (recognition), `PP-LCNet_x1_0_textline_ori` (textline orientation), and `PP-OCRv5_mobile_det` (when selecting `Standard` mode) download automatically from PaddleOCR's official host (`BOS`) into `~/.paddlex/official_models/` during the first OCR execution.

---

## Local Application Startup

Open two terminals from the repository root (`LabelGuard-AI/`):

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
# Windows PowerShell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
```bash
# macOS / Linux
cd backend
./.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend (`http://localhost:5173`):**
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in a browser. API documentation is available at `http://127.0.0.1:8000/docs`.

---

## Testing Instructions

Run the full backend test suite (25 tests covering upload validation, declaration parsing, Indian compliance screening rules, EXIF orientation, ReportLab PDF rendering, and live CPU inference in both `custom` and `pretrained` modes; uses bundled `dataset/sample_images/` automatically if the raw dataset is not extracted locally):

```powershell
# Windows PowerShell
cd backend
.\.venv\Scripts\python.exe -m pytest tests -v
```
```bash
# macOS / Linux
cd backend
./.venv/bin/python -m pytest tests -v
```

Verify TypeScript compilation and the Vite production bundle:
```bash
npm --prefix frontend run build
```

---

## Limitations

1. **Detection Granularity & Micro-Print**: Although 3-epoch fine-tuning more than doubled recall (`23.85% -> 59.79%` held-out test), tiny dense nutrition print and merged line-level boxes remain challenging (`63.68%` precision / `61.67%` H-mean on held-out test).
2. **CPU Inference Latency**: On CPU, localizing denser text regions with the fine-tuned detector increases downstream text-recognition calls (`~4–11 s` per packaging photo depending on resolution and density).
3. **Non-Text Pictorial Emblems**: Mandatory Indian statutory symbols (FSSAI emblem, green/brown Veg/Non-Veg marks) are graphical emblems rather than text and are flagged for manual visual verification.
4. **Domain & Legal Boundaries**: OCR recognition confidence reflects character-read certainty only—not measured factual accuracy or legal compliance status.
5. **External Colab Artifacts**: The full multi-epoch Colab training stdout log, executed Colab notebook, and unexported `best_accuracy.pdparams` checkpoint reside separately on Google Drive ([EVIDENCE_README.txt](evaluation/EVIDENCE_README.txt)); therefore, step/epoch training loss curves are omitted rather than reconstructed.

---

## Dataset Attribution and References

- **Dataset**: Ghosal, S., et al. (2023). *Food Packaging OCR Dataset*, Mendeley Data, Version 2. DOI: `10.17632/3cpx2fmn3r.2` (https://data.mendeley.com/datasets/3cpx2fmn3r/2). Licensed under **CC BY 4.0**.
- **OCR Framework**: PaddlePaddle / PaddleOCR (`PP-OCRv5_mobile_det`, `PP-OCRv5_mobile_rec`, commit `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`), Apache License 2.0 (https://github.com/PaddlePaddle/PaddleOCR).
- **Regulatory Texts**: Food Safety and Standards (Labelling and Display) Regulations, 2020 (FSSAI); Legal Metrology (Packaged Commodities) Rules, 2011 (Ministry of Consumer Affairs, Government of India). Full bibliography: [docs/REFERENCES.md](docs/REFERENCES.md).
