# Dataset Audit & Validation Report: Food Packaging OCR Dataset

**Project**: LabelGuard AI (CSE471 Deep Learning in Computer Vision)  
**Audit & Extraction Date**: November 20, 2026  
**Status**: Extracted, Validated, and Audited (Preserved Native PaddleOCR Format)  

---

## 1. Archive Location, Extraction & Storage Integrity

- **Original Archive Path**: `D:\LabelGuard-AI\dataset\raw\Food Packaging OCR Dataset.zip`
- **Archive Status**: Preserved intact without modification or deletion. Excluded from Git via `.gitignore`.
- **Archive Size (Compressed)**: 2,561,540,317 bytes (2.385 GiB / 2.562 GB).
- **Available Disk Space (D: Drive)**: 570+ GiB available (exceeds 4 GiB prerequisite).
- **Extraction Directory**: `D:\LabelGuard-AI\dataset\raw\extracted\Food Packaging OCR Dataset`
- **Total Extracted Size on Disk**: 2,649,764,255 bytes (2.468 GiB / 2.650 GB).
- **Total Archive & Extracted Entries**: 21,862 entries (15 directories, 21,847 files).

### Integrity Check Results
- `zipfile.testzip()` CRC-32 Validation: **100% Passed (zero bad files)**.
- Path traversal / Zip-slip security validation: **100% Passed (all files confined strictly within `dataset/raw/extracted/`)**.
- File format breakdown: **21,840 JPEG (`.jpg`) images** + **7 annotation / documentation (`.txt`) files**.

---

## 2. Directory Layout & Dataset Split Architecture

The extracted dataset contains two complementary sub-frameworks: text detection (`det`) and text recognition (`rec`).

```
Food Packaging OCR Dataset/
├── README.txt
├── det/                               # Full packaging images for text detection
│   ├── train/ (8,736 images)          # labels.txt -> 224,980 text bounding quads
│   ├── valid/ (1,092 images)          # labels.txt -> 28,475 text bounding quads
│   └── test/  (1,092 images)          # labels.txt -> 27,302 text bounding quads
└── rec/                               # Cropped word/line images for text recognition
    ├── train/ (8,736 images)          # labels.txt -> 8,736 transcription strings
    ├── valid/ (1,092 images)          # labels.txt -> 1,092 transcription strings
    └── test/  (1,092 images)          # labels.txt -> 1,092 transcription strings
```

### Partitioning Breakdown

| Split | Detection Images | Detection Quads | Mean Quads/Image | Recognition Crops | Split Share |
|---|---|---|---|---|---|
| `train` | 8,736 | 224,980 | 25.75 | 8,736 | 80.0% |
| `valid` | 1,092 | 28,475 | 26.08 | 1,092 | 10.0% |
| `test`  | 1,092 | 27,302 | 25.00 | 1,092 | 10.0% |
| **Total** | **10,920** | **280,757** | **25.71** | **10,920** | **100.0%** |

---

## 3. Deep Dataset Validation Findings

Every image and annotation entry in `det/train`, `det/valid`, and `det/test` was comprehensively validated:

| Validation Criterion | `det/train` | `det/valid` | `det/test` | Combined Status |
|---|---|---|---|---|
| **Image File Existence** | 8,736 / 8,736 | 1,092 / 1,092 | 1,092 / 1,092 | **0 Missing Files** |
| **Image Readability (PIL verify)** | 8,736 / 8,736 | 1,092 / 1,092 | 1,092 / 1,092 | **0 Corrupt Images** |
| **Annotation JSON Parsing** | 8,736 / 8,736 | 1,092 / 1,092 | 1,092 / 1,092 | **0 Parse Errors** |
| **Vertex Count (`len(points) == 4`)** | 224,980 / 224,980 | 28,475 / 28,475 | 27,302 / 27,302 | **100% 4-Point Quads** |
| **Polygon Area (Shoelace $\text{Area} > 0$)** | 224,980 / 224,980 | 28,475 / 28,475 | 27,302 / 27,302 | **0 Zero-Area / Degenerate** |
| **Ignored Annotations (`###`)** | 0 | 0 | 0 | **0 Ignored Entries** |
| **Empty Transcriptions** | 0 | 0 | 0 | **0 Empty Entries** |
| **Coordinate Bounds Check** | 0 out of bounds | 0 out of bounds | 11 raw / 0 EXIF | **100% In Bounds (EXIF-aware)** |

### EXIF Orientation Finding (`det/test/0070.jpg`)
During initial coordinate validation, 11 bounding box points in `det/test/0070.jpg` exceeded raw image dimensions ($400 \times 225\text{ px}$). Deep inspection revealed that `0070.jpg` contains an EXIF Orientation metadata tag (`tag 274: 6`, Rotate 90° Clockwise).
When loaded with standard EXIF transposition (`ImageOps.exif_transpose`), the resolved orientation is $225 \times 400\text{ px}$, and all 11 bounding box coordinates reside strictly within image bounds.

### Image Deduplication and Content Hash Analysis (SHA-256)
- **Intra-split content duplicates**:
  - `det/train`: 8,730 unique hashes (6 duplicate image pairs).
  - `det/valid`: 1,091 unique hashes (1 duplicate image pair).
  - `det/test`: 1,092 unique hashes (0 duplicates).
- **Cross-split content duplicates**:
  - `train` $\cap$ `valid`: 1 shared image (`train/4736.jpg` $\leftrightarrow$ `valid/0572.jpg`).
  - `train` $\cap$ `test`: 2 shared images (`train/7237.jpg` $\leftrightarrow$ `test/0914.jpg`, `train/4744.jpg` $\leftrightarrow$ `test/0594.jpg`).
  - `valid` $\cap$ `test`: 0 shared images.
- **Cross-split data leakage assessment**: The cross-split overlap is negligible (3 instances across 10,920 images, or **0.027%**). The original benchmark split is fully preserved without reshuffling.

---

## 4. Geometric Correction: Why YOLO-OBB Does Not Preserve Arbitrary Quadrilaterals

An important architectural correction must be documented regarding polygon conversion:

> **Correction**: The initial assumption that converting 4-point packaging annotations to YOLO Oriented Bounding Box (OBB) format incurs zero information loss is **incorrect**.

### Mathematical and Geometric Justification:
1. **YOLO-OBB Constraint**: YOLO-OBB formats (such as Ultralytics YOLOv8-OBB) are mathematically parameterized as **oriented rectangles**:
   $$\text{OBB} = (x_c, y_c, w, h, \theta) \quad \text{or} \quad 4 \text{ vertices with orthogonal edges } (v_1 v_2 \perp v_2 v_3)$$
2. **Food Packaging Surface Realities**: In food packaging, text frequently appears on non-planar surfaces (cylindrical cans, bottles, flexible pouches) and under perspective camera projection. Consequently, the 4 vertices form **arbitrary, non-orthogonal quadrilaterals** (trapezoids or irregular quads).
3. **Geometric Dilation & Distortion**: Converting an arbitrary non-rectangular quadrilateral to an OBB requires computing the **minimum bounding rotated rectangle** ($\text{MinAreaRect}$). This envelope inevitably dilates the bounding box, includes non-text background artifacts, overlaps neighboring lines in dense nutrition tables, and distorts the true text boundary.
4. **Architectural Superiority of PaddleOCR DBNet**: PaddleOCR's DBNet / DBNet++ detection architecture is specifically designed for arbitrary convex polygons. It generates probability and threshold maps directly over arbitrary quadrilaterals using Vatti polygon clipping, without requiring rectangular orthogonality.
5. **Decision**: Preserving the native PaddleOCR annotation format avoids geometric loss and directly supports the planned fine-tuning of the pretrained **PP-OCRv5 Mobile detection model**.

---

## 5. Visual Inspection Artifacts

12 representative packaging samples spanning all operational conditions were generated and saved to [evaluation/dataset_inspection/visual_samples/](../evaluation/dataset_inspection/visual_samples):

1. `horizontal_train_0017.jpg`: Horizontal clean packaging front (8 boxes).
2. `horizontal_train_0030.jpg`: Horizontal product brand and subtitle (13 boxes).
3. `horizontal_train_0040.jpg`: Horizontal beverage carton text (12 boxes).
4. `tilted_train_0003.jpg`: Curved text on cylindrical cocoa tin (30 boxes).
5. `tilted_train_0007.jpg`: Extreme angular tilt and rotated package (17 boxes).
6. `tilted_train_0016.jpg`: Slanted pouch edge text (24 boxes).
7. `dense_train_0012.jpg`: Dense nutritional values and ingredients panel (69 boxes).
8. `dense_train_0036.jpg`: Dense multi-column packaging specification back (61 boxes).
9. `dense_train_0058.jpg`: Extremely dense packaging panel (118 boxes).
10. `difficult_train_0004.jpg`: Multilingual seafood packaging with dates and Chinese characters (31 boxes).
11. `difficult_train_0076.jpg`: Complex stylized packaging with multiple font scales (40 boxes).
12. `difficult_test_0070.jpg`: Sriracha bottle with EXIF 90° orientation tag and vertical text (18 boxes).

---

## 6. Reproducible Inspection Notebook

The inspection and validation pipeline has been codified in:
- [notebooks/01_dataset_inspection.ipynb](../notebooks/01_dataset_inspection.ipynb)

The notebook includes:
- Dataset citations, task specifications, and licensing terms.
- Robust cross-platform environment configuration (supporting local workstation paths and Google Drive Colab mounting).
- Tab-delimited annotation parser.
- Statistical metric computation and Pandas summary tables.
- Shoelace polygon area and EXIF-aware boundary validation.
- Matplotlib / PIL polygon overlay visualization.
- Character distribution and vocabulary analysis (top characters: E, e, A, R, T, S, a, O, N, I).
- Indian packaging regulatory domain analysis (FSSAI, Legal Metrology, mandatory statutory declarations).
- Automated summary export to [evaluation/dataset_inspection/](../evaluation/dataset_inspection).

---

## 7. Next Dataset Preparation Recommendations for LabelGuard AI

1. **Retain Native PaddleOCR Layout**: Maintain the extracted dataset in `dataset/raw/extracted/Food Packaging OCR Dataset/` as the primary pre-training / fine-tuning corpus for PP-OCRv5 Mobile text detection.
2. **Dedicated Indian Packaging Emblem Corpus**: The dataset provides generic text boundaries and OCR transcriptions. It does not annotate statutory Indian visual emblems (`fssai_logo`, `veg_symbol`, `nonveg_symbol`). A separate, small-scale annotation task (~250–500 images) using a lightweight detector (YOLOv8n) is recommended for emblem classification.
3. **Deterministic Regex Engine for Compliance**: Use regex and string token parsers downstream of PP-OCR to extract 14-digit FSSAI licenses, MRP currency formats, and expiry dates from the recognized text.
