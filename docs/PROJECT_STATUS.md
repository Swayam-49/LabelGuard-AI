# Project Status: LabelGuard AI

**Project Name**: LabelGuard AI  
**Course**: CSE471 — Deep Learning in Computer Vision  
**Document**: Project Status, Architectural Audit & Academic Tracking  
**Date**: December 7, 2026  
**Status Version**: 4.0.0 (Experimental Evaluation Complete; Custom Detector Verified & Integrated)  

---

## 1. Project Overview & Problem Statement

### 1.1 Academic Context
LabelGuard AI is an applied deep learning computer vision and compliance-assistance project developed for CSE471 (Deep Learning in Computer Vision). The goal of the project is to construct an end-to-end vision pipeline capable of localizing, recognizing, and auditing mandatory regulatory declarations on packaged consumer goods distributed in India.

### 1.2 Problem Statement
Packaged food and consumer products in India are subject to strict statutory labeling regulations governed primarily by:
- The **Food Safety and Standards Authority of India (FSSAI)** under the *Food Safety and Standards (Packaging and Labelling) Regulations, 2011* and *Food Safety and Standards (Labelling and Display) Regulations, 2020*.
- The **Ministry of Consumer Affairs** under the *Legal Metrology (Packaged Commodities) Rules, 2011*.

These mandates require every retail package to legibly display specific statutory declarations:
1. **FSSAI License Number & Emblem**: 14-digit format and regulatory mark.
2. **Veg/Non-Veg Categorization Emblem**: Mandatory green or brown/red square-dot dietary indicator.
3. **Nutritional Information Panel**: Energy, protein, carbohydrate, total sugars, added sugars, total fat, saturated fat, trans fat, and sodium.
4. **Legal Metrology Stamps**: Maximum Retail Price (MRP inclusive of all taxes), Net Quantity, Manufacturing/Packaging Date, Best Before/Expiry Date, and Manufacturer/Packer contact details.
5. **Ingredients & Allergen Declarations**: Ordered ingredient list and bolded allergen declarations.

### 1.3 Computer Vision Challenges
Packaging label verification presents severe computer vision challenges:
- **Non-Planar Surfaces**: Cylindrical cans, glass bottles, deformable sachets, and flexible pouches cause perspective distortion and curvilinear text warping.
- **Complex Topographies**: Dense multi-lingual text, varied typography, arbitrary orientations (horizontal, angled, vertical), and decorative branding backgrounds.
- **Surface Artifacts**: Plastic specular glare, metallic reflections, micro-perforations, and low ink-to-surface contrast.

LabelGuard AI investigates deep learning text detection and optical character recognition combined with deterministic regulatory rule engines to assist human auditors in identifying labeling omissions and compliance anomalies.

---

## 2. Implemented Features

The following features have been implemented, verified, and tested in the repository:

### 2.1 Backend Service Foundation (`FastAPI`)
- **Application Factory**: Modular FastAPI instance configured with Starlette CORS middleware supporting cross-origin communication with local React clients.
- **Health Verification Endpoint**: `GET /health` returning service health status and project identifier (`LabelGuard AI`).
- **Packaging Upload Endpoint**: `POST /api/v1/inspections/upload` accepting multiple image files simultaneously.
- **Binary Image Validation**:
  - Whitelist validation of extensions (`.jpg`, `.jpeg`, `.png`, `.webp`).
  - MIME type verification (`image/jpeg`, `image/png`, `image/webp`).
  - File size bounds checking enforcing a $10\text{ MB}$ per-file limit.
  - Pillow structural verification (`Image.open()` and `img.verify()`) to reject empty files, corrupted byte streams, or spoofed non-image payloads.
  - Resolution and dimension extraction ($W \times H\text{ px}$) from verified headers.
- **Inspection Persistence & Normalized Image Delivery**: Stores inspection manifests (`backend/storage/inspections/{inspection_id}.json`), serves EXIF-normalized image streams (`GET /api/v1/inspections/{inspection_id}/files/{file_id}`), and exposes inspection retrieval (`GET /api/v1/inspections/{inspection_id}`).
- **Isolated Python 3.12 CPU OCR Worker & Custom Detector Default**: Executes `PP-OCRv5_mobile_det` (defaulting to the Colab-exported custom fine-tuned weights at `models/custom_ppocrv5_mobile_det/` while keeping official pretrained `PP-OCRv5_mobile_det` available for side-by-side comparison) and official pretrained `PP-OCRv5_mobile_rec` (PaddlePaddle 3.3.1 / PaddleOCR 3.8.0) on CPU in `.venv-ocr` via [ocr_adapter.py](../backend/app/services/ocr_adapter.py) and [run_ocr.py](../backend/ocr_worker/run_ocr.py), with `GET /api/v1/inspections/ocr/status` readiness checks and `POST /api/v1/inspections/{inspection_id}/analyze`.
- **Regulatory Field Extraction Engine**: [extraction_service.py](../backend/app/services/extraction_service.py) extracts 12 statutory declarations with NFKC normalization, line grouping, contextual false-positive guards, incomplete-expiry flagging, cross-image conflict checks, OCR recognition confidence, and polygon evidence links.
- **Separated Rule-Based Compliance Engine**: [indian_packaging_rules.py](../backend/app/rules/indian_packaging_rules.py) & [compliance_service.py](../backend/app/services/compliance_service.py) assign strictly 5 statuses (`Detected`, `Potential issue`, `Not detected`, `Requires manual verification`, `Not applicable`) with explicit regulatory citations and legal disclaimer.
- **Downloadable PDF Inspection Report**: [pdf_report_service.py](../backend/app/services/pdf_report_service.py) generates downloadable inspection PDFs (`GET /api/v1/inspections/{inspection_id}/report.pdf`) embedding annotated EXIF-corrected product thumbnails, declarations, findings, evidence, and scope limitations.

### 2.2 Light-Mode Evidence Inspection Frontend (`React + Vite + TypeScript`)
- **Single-Product Multi-Angle Upload UI**: Restrained light-mode workspace (`#FAFAF9` / `#FFFFFF` / `#244D41`) with drag-and-drop and file-picker staging guiding users to upload multiple angles of the same product (`JPG`, `JPEG`, `PNG`, `WEBP`, $\le 10\text{ MB}$ per image) and inline per-file validation reporting.
- **Interactive Polygon Overlays & Evidence Review**: Two-column (`45% / 55%`) evidence review workspace with zoom controls (`100%–250%`), interactive SVG polygon overlays, multi-image thumbnail switching, clickable declaration tables, filtered regulatory screening, and secondary Raw OCR text view.
- **Detector Selection & PDF Export**: Defaults to **Fine-tuned detector** (`custom`), preserves **Standard detector** (`pretrained`) in collapsible settings for direct comparison, and exports Inspection PDFs (`Download report`).

### 2.3 Dataset Audit, Extraction & Validation
- **Safe Extraction Pipeline**: Validated archive integrity of the 2.385 GiB archive and extracted 10,920 detection images into `dataset/raw/extracted/`.
- **Annotation Schema Audit**: Verified native PaddleOCR 4-point quadrilateral polygon schema (`[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]`) with UTF-8 transcriptions and ignored (`###`) masks.
- **Dataset Health Validation**:
  - 0 missing images across all splits.
  - 0 unreadable/corrupted image files.
  - 0 invalid polygon coordinate counts (100% quadrilaterals).
  - 0 zero-area polygons.
  - EXIF orientation tag resolution (tag 274: 6) normalizing test split coordinates within image bounds.
- **Visual Inspection Portfolio**: Generated 12 visual preview assets under `evaluation/dataset_inspection/visual_samples/` documenting dense, horizontal, tilted, and difficult packaging geometries.
- **Reproducible Dataset Notebook**: Created [notebooks/01_dataset_inspection.ipynb](../notebooks/01_dataset_inspection.ipynb) executable in Google Colab or local Jupyter.

### 2.4 Official PaddleOCR Training & Experiment Notebook
- Created [notebooks/02_model_training.ipynb](../notebooks/02_model_training.ipynb) implementing an end-to-end fine-tuning workflow using official PaddleOCR tools (`tools/train.py`, `tools/eval.py`, `tools/export_model.py`) pinned to commit `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`.
- Formulated SHA-256 deduplication logic identifying cross-split data leakage and intra-training duplicates, producing clean manifests without altering original data files.
- Prepared execution scripts for Colab GPU runtime verification, pretrained baseline evaluation, smoke testing, and cosine-annealed fine-tuning.

---

## 3. Features Currently Under Development

1. **Final Academic Manuscript Compilation**: Consolidating verified experimental evidence, benchmark figures ([RESULTS.md](../evaluation/RESULTS.md)), and system verification results into the final CSE471 IEEE academic report.

---

## 4. Planned Features

1. **Indian Statutory Symbol Detector**:
   - Complementary lightweight classifier for pictorial emblems (FSSAI emblem, green vegetarian dot, brown non-vegetarian symbol).
2. **Production Containerization**:
   - `Dockerfile` and `docker-compose.yml` for unified deployment of backend, OCR runtime, and frontend services.

---

## 5. Dataset Details & Validation Results

### 5.1 Dataset Specifications
- **Dataset Name**: Food Packaging OCR Dataset
- **Hosting Repository**: Mendeley Data, Version 2
- **Persistent Identifier (DOI)**: `10.17632/3cpx2fmn3r.2`
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Archive Size**: ~2.385 GiB compressed (`Food Packaging OCR Dataset.zip`)
- **Total Detection Images**: 10,920 packaging images
- **Total Quadrilateral Text Regions**: 280,757 annotations

### 5.2 Split Breakdown & Annotation Density

| Split | Image Count | Total Text Polygons | Mean Polygons / Image | Min Polygons | Max Polygons |
|---|---|---|---|---|---|
| **Train** | 8,736 | 224,980 | 25.75 | 1 | 617 |
| **Validation** | 1,092 | 28,475 | 26.08 | 1 | 626 |
| **Test** | 1,092 | 27,302 | 25.00 | 1 | 283 |
| **Total** | **10,920** | **280,757** | **25.71** | **1** | **626** |

### 5.3 SHA-256 Deduplication & Partitioning Protocol
An audit revealed exact SHA-256 binary duplicate images across partitions:
- **Cross-Split Duplicates (Train $\leftrightarrow$ Valid)**: `train/4736.jpg` $\leftrightarrow$ `valid/0572.jpg` (excluded from training).
- **Cross-Split Duplicates (Train $\leftrightarrow$ Test)**:
  - `train/7237.jpg` $\leftrightarrow$ `test/0914.jpg` (excluded from training).
  - `train/4744.jpg` and `train/4739.jpg` $\leftrightarrow$ `test/0594.jpg` (both excluded from training).
- **Intra-Train Duplicates**: Images `4737.jpg`, `4741.jpg`, `4742.jpg`, `4743.jpg`, `4745.jpg` duplicate one another. Five redundant copies were excluded while retaining one primary representative.

**Resulting Manifest Counts**:
- Clean Deduplicated Training Manifest: **8,727 images** (9 redundant/leaking images excluded).
- Clean Validation Manifest: **1,092 images** (100% preserved).
- Clean Test Manifest: **1,092 images** (100% held-out, completely untouched).

### 5.4 Semantic Scope of Dataset
The dataset annotations represent **generic text bounding quadrilaterals and textual transcriptions**. The dataset **does not contain semantic class labels** such as `mrp`, `expiry_date`, `fssai_no`, or `net_quantity`. Consequently, semantic classification must occur downstream via entity parsing rather than directly within the text detection network.

---

## 6. Model Architecture & Training Configuration

### 6.1 Architecture Overview (`PP-OCRv5_mobile_det`)
The selected text detection model is the mobile variant of PaddleOCR's fifth-generation architecture:
- **Model Type**: Arbitrary-shape text detection (`det`).
- **Detection Algorithm**: Real-Time Differentiable Binarization (`DBNet`).
- **Backbone**: `PPLCNetV3` with scale factor $0.75$, a lightweight convolutional backbone optimized for mobile and CPU/edge inference.
- **Neck**: Residual Squeeze-and-Excitation Feature Pyramid Network (`RSEFPN`) with 96 output channels and residual shortcut connections.
- **Head**: `DBHead` estimating probability maps, threshold maps, and binarization maps with $k=50$.
- **Loss Formulation**: `DBLoss` combining probability map Dice Loss, threshold map Binary Cross-Entropy (BCE) Loss with Online Hard Example Mining (OHEM ratio 3), $\alpha=5.0$, $\beta=10.0$.
- **Post-Processing**: `DBPostProcess` (binarization threshold $0.3$, polygon box threshold $0.6$, max candidates $1000$, unclip expansion factor $1.5$).

### 6.2 Upstream Lineage & Configuration
- **Repository**: Official PaddlePaddle/PaddleOCR (`https://github.com/PaddlePaddle/PaddleOCR.git`)
- **Pinned Git Commit**: `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`
- **Base Configuration File**: `configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml`
- **Pretrained Checkpoint File**: `PP-OCRv5_mobile_det_pretrained.pdparams`
- **Training Codebase**: Official `tools/train.py` and `tools/eval.py` (no hand-written architectural substitutes).

### 6.3 Executed Fine-Tuning Hyperparameters
Recorded directly from [finetuned_validation_config.yml](../evaluation/finetuned_validation_config.yml) and [finetuned_test_config.yml](../evaluation/finetuned_test_config.yml):
- **Optimizer**: Adam ($\beta_1=0.9, \beta_2=0.999$, L2 regularizer factor $5.0 \times 10^{-5}$).
- **Learning Rate Schedule**: Cosine Annealing with Warmup (warmup $1$ epoch, initial learning rate $0.0001$).
- **Batch Size**: $4$ (`batch_size_per_card: 4`, `num_workers: 2`) during training; $1$ during evaluation.
- **Epoch Budget**: $3$ epochs (`finetune_3epochs`, best checkpoint `best_accuracy` selected via `DetMetric` validation H-mean at `eval_batch_step: [0, 2182]`).
- **Data Augmentation**: `CopyPaste`, Horizontal flip ($p=0.5$), random affine rotation ($-10^\circ$ to $+10^\circ$), scale resize ($[0.5, 3]$), random aspect-ratio cropping ($640 \times 640$), and Vatti polygon shrinking (`shrink_ratio: 0.4`, `min_text_size: 8`).

---

## 7. Verified Baseline & Fine-Tuned Evaluation Results

Full experimental documentation, raw configuration/log provenance, and publication-grade figures are recorded in [evaluation/RESULTS.md](../evaluation/RESULTS.md) and [final_comparison.json](../evaluation/metrics/final_comparison.json).

### 7.1 Validation & Held-Out Test Quantitative Comparison (`PP-OCRv5_mobile_det`)

| Split (`n = 1,092`) | Model | Precision | Recall | H-mean ($F_1$) | Throughput (T4 GPU) | Source Artifact |
|---|---|---|---|---|---|---|
| **Validation** | **Pretrained Baseline** | `0.484509` (`48.45%`) | `0.224942` (`22.49%`) | `0.307242` (`30.72%`) | `9.06 FPS` | [baseline_metrics.json](../evaluation/baseline_metrics.json) |
| **Validation** | **Fine-Tuned (3 Epochs)** | **`0.666564` (`66.66%`)** | **`0.610255` (`61.03%`)** | **`0.637168` (`63.72%`)** | **`9.29 FPS`** | [finetuned_validation.json](../evaluation/finetuned_validation.json) |
| **Test (Held-Out)** | **Pretrained Baseline** | `0.488802` (`48.88%`) | `0.238478` (`23.85%`) | `0.320560` (`32.06%`) | `8.79 FPS` | [pretrained_test.json](../evaluation/pretrained_test.json) / [pretrained_test(1).log](../evaluation/pretrained_test(1).log) |
| **Test (Held-Out)** | **Fine-Tuned (3 Epochs)** | **`0.636779` (`63.68%`)** | **`0.597881` (`59.79%`)** | **`0.616717` (`61.67%`)** | **`8.63 FPS`** | [finetuned_test.json](../evaluation/finetuned_test.json) |

### 7.2 Scientific Interpretation of Experimental Results
- **Recall & H-mean Improvement**: Domain fine-tuning on `8,727` deduplicated packaging images increased validation recall by **`+38.53 pp`** (`22.49%` → `61.03%`) and held-out test recall by **`+35.94 pp`** (`23.85%` → `59.79%`), driving H-mean from `30.72%` to **`63.72%`** on validation (`+32.99 pp`) and from `32.06%` to **`61.67%`** on unseen test images (`+29.62 pp`).
- **Throughput Parity & Scope**: Evaluation throughput remained steady (`~8.6–9.3 FPS` on NVIDIA T4 GPU) because the model architecture and `DBPostProcess` settings were unchanged. Detection H-mean measures text polygon localization only and does not represent end-to-end OCR transcription accuracy or legal compliance.
- **Visual Comparison Artifacts**: Generated charts ([validation_vs_test_comparison.png](../evaluation/figures/validation_vs_test_comparison.png) / `.svg`, [metric_gains_and_throughput.png](../evaluation/figures/metric_gains_and_throughput.png) / `.svg`) and genuine side-by-side held-out test detection visualizations ([pretrained_vs_finetuned_predictions.png](../evaluation/figures/pretrained_vs_finetuned_predictions.png), [prediction_summary.json](../evaluation/visualizations/prediction_summary.json)).

### 7.3 Local Custom vs. Pretrained API Comparison (4 Packaging Photos)
Recorded in [detector_comparison.json](../evaluation/detector_comparison.json) using identical CPU recognition (`PP-OCRv5_mobile_rec`) across `0002.jpg`, `0021.jpg`, `0026.jpg`, and `4123.jpg`:
- **Pretrained (`Standard`)**: `49` text regions (`11` / `20` / `9` / `9`), mean OCR recognition confidence `0.8016`, `23.68 s` API latency.
- **Custom Fine-Tuned**: `104` text regions (`26` / `28` / `34` / `16`), mean OCR recognition confidence `0.7632`, `39.93 s` API latency.
- Note: Region counts and OCR recognition confidence are execution telemetry, not benchmark H-mean accuracy.

---

## 8. Technology Stack Summary

| Layer | Component | Version / Specification | Role in LabelGuard AI |
|---|---|---|---|
| **Frontend** | React | `^18.3.1` | Declarative user interface |
| **Frontend** | TypeScript | `~5.6.2` | Type-safe state management |
| **Frontend** | Vite | `^5.4.11` | High-speed frontend build tooling |
| **Frontend** | Styling | CSS Custom Properties | Restrained light-mode review workspace |
| **Backend** | Python | `>=3.10` (Dev: `3.14.4`) | Backend programming runtime |
| **Backend** | FastAPI | `0.115.0+` | Asynchronous REST API framework |
| **Backend** | Uvicorn | `0.30.0+` | ASGI production application server |
| **Backend** | Pydantic | `2.8.0+` | Schema declaration and validation |
| **Backend** | Pillow | `13.0.0+` | Binary image verification and metadata extraction |
| **Backend** | python-multipart | `0.0.34+` | Streaming multipart file uploads |
| **Backend** | ReportLab & pypdf | `reportlab>=4.0`, `pypdf>=4.0` | PDF inspection report generation and verification |
| **OCR Runtime** | Python 3.12 (`.venv-ocr`) | `paddlepaddle 3.3.1`, `paddleocr 3.8.0` | Isolated CPU OCR inference (`PP-OCRv5_mobile_det`/`rec`) |
| **Testing** | Pytest & HTTPX | `pytest>=8.0`, `httpx>=0.27` | Backend test runner and API client |
| **Model** | PaddlePaddle-GPU | `3.0.0-beta2` (Colab) | Deep learning framework (`PP-OCRv5_mobile_det`) |
| **Model** | PaddleOCR | Commit `dab3fe3` | Upstream text detection library |
| **Training Runtime** | Google Colab | NVIDIA T4 ($16\text{ GB}$ VRAM) | Model fine-tuning and evaluation |

---

## 9. Automated Test Results

The backend automated test suite (`backend/tests/`) includes unit tests for extraction and compliance rules, upload/API validation, PDF generation/polygon alignment, and live CPU OCR pipeline execution via `pytest`. Verification is re-run after final edits (25 tests total across `test_compliance.py`, `test_extraction.py`, `test_health.py`, `test_inspections.py`, `test_ocr_integration.py`, and `test_pdf_report.py`).

### Frontend Build Verification
Executing `npm --prefix frontend run build` verifies TypeScript compilation (`tsc`) and Vite production bundling cleanly with exit code `0`.

---

## 10. Current Limitations & Scope Boundary

1. **Text Localization vs Semantic Meaning**:
   The detection model localizes arbitrary text polygons regardless of linguistic or legal meaning. It does not natively output semantic classes (such as `mrp`, `net_quantity`, or `expiry_date`).
2. **Statutory Graphic Emblems**:
   Mandatory Indian statutory symbols (FSSAI logo, Green Vegetarian symbol, Brown Non-Vegetarian symbol) are pictorial emblems, not text. They are outside the capability of an OCR text detector and require dedicated image classification.
3. **Separately Stored Colab Training Artifacts**:
   Static exported weights and final validation/test JSON+YAML+log evidence are preserved locally, while the full multi-epoch training stdout log, executed Colab notebook, and dynamic `best_accuracy.pdparams` checkpoint reside separately on Google Drive ([EVIDENCE_README.txt](../evaluation/EVIDENCE_README.txt)).
4. **No Legal Certification & Confidence Interpretation**:
   LabelGuard AI is designed strictly as an automated compliance-assistance and screening tool. OCR recognition confidence measures character-read certainty—not measured accuracy or probability of legal compliance.
5. **CPU Inference Latency**:
   Custom detector localizes more dense text regions per image (`104` vs `49` across 4 test photos), increasing CPU text-recognition pass latency (`~40 s` vs `~24 s` for 4 images).

---

## 11. Remaining Project Milestones

```
[ Milestone 1: Initialization, Data Audit & Baseline ] ── (COMPLETED)
[ Milestone 2: Light-Mode MVP & PDF Reporting ] ────────── (COMPLETED)
[ Milestone 3: Custom Detector Export & Integration ] ─── (COMPLETED)
     ├── Exported custom PP-OCRv5 Mobile detector active by default
     └── Pretrained vs. custom side-by-side comparison verified
            │
            ▼
[ Milestone 4: Final Academic Evaluation & Evidence ] ── (COMPLETED)
     ├── Validation & held-out test metrics recorded (+29.62 pp test H-mean)
     └── Publication charts, RESULTS.md & visual predictions generated
            │
            ▼
[ Milestone 5: Academic Report Submission ] ──────────────── (READY)
     └── Compile final CSE471 Academic Project PDF Report & GitHub submission
```

---

## 12. Academic Submission Deliverables Checklist

- [x] **Project Repository & Version Control**: Structured Git repository with zero binary/raw dataset bloat.
- [x] **Dataset Audit & Reproducibility Documentation**: [dataset_audit.md](dataset_audit.md) and [01_dataset_inspection.ipynb](../notebooks/01_dataset_inspection.ipynb).
- [x] **Experiment & Training Plan**: [model_training_plan.md](model_training_plan.md) and [02_model_training.ipynb](../notebooks/02_model_training.ipynb).
- [x] **Pretrained Baseline Evaluation Record**: Exact metrics recorded in [baseline_metrics.json](../evaluation/baseline_metrics.json).
- [x] **Exported Custom Inference Model**: [custom_ppocrv5_mobile_det](../models/custom_ppocrv5_mobile_det) (`inference.json`, `inference.pdiparams`, `inference.yml`).
- [x] **Functional Full-Stack Application with Custom Model**: Verified FastAPI backend, Python 3.12 CPU OCR pipeline, light-mode React workspace, and PDF inspection report export.
- [x] **Held-Out Test Benchmark & Qualitative Visuals**: Verified validation & held-out test metrics ([RESULTS.md](../evaluation/RESULTS.md)), PNG/SVG comparison charts, and held-out test side-by-side prediction visualizations ([pretrained_vs_finetuned_predictions.png](../evaluation/figures/pretrained_vs_finetuned_predictions.png)).
- [ ] **Final CSE471 Academic Project PDF Report**: Comprehensive academic report formatted to standard conference/course guidelines.
