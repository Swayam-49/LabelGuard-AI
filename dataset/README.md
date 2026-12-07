# Food Packaging OCR Dataset

**Project**: LabelGuard AI — Packaging Compliance Assistance (CSE471 Deep Learning in Computer Vision)  
**Task Focus**: Packaging Text Localization & Recognition for Statutory Compliance Verification

---

## 1. Overview & Dataset Profile

The **Food Packaging OCR Dataset** is a comprehensive benchmark dataset curated for text detection and text recognition on retail food and beverage product packaging. It captures packaging surfaces across cartons, bottles, cans, flexible pouches, and plastic tubs under diverse lighting conditions, angles, curved geometries, and packaging materials.

- **Primary Tasks**:
  1. `det` — Text Region Detection (bounding polygon localization on full packaging)
  2. `rec` — Text Recognition (character transcription on cropped text words/lines)
- **Annotation Format**: Native **PaddleOCR (PP-OCR)** dataset convention (`det` JSON quads and `rec` transcription maps).
- **Total Images**: 21,840 images (10,920 full packaging detection images + 10,920 cropped recognition images).
- **Total Labeled Text Regions**: 280,757 quadrilaterals across the detection splits.

---

## 2. Directory Structure

```
dataset/
├── raw/
│   ├── Food Packaging OCR Dataset.zip     # Original archive (preserved, ignored in git)
│   └── extracted/                         # Extracted files (ignored in git)
│       └── Food Packaging OCR Dataset/
│           ├── README.txt                 # Dataset original documentation
│           ├── det/                       # Text Detection Task
│           │   ├── train/
│           │   │   ├── images/            # 8,736 packaging images (0001.jpg - 8736.jpg)
│           │   │   └── labels.txt         # 8,736 lines (224,980 polygon annotations)
│           │   ├── valid/
│           │   │   ├── images/            # 1,092 packaging images (0001.jpg - 1092.jpg)
│           │   │   └── labels.txt         # 1,092 lines (28,475 polygon annotations)
│           │   └── test/
│           │       ├── images/            # 1,092 packaging images (0001.jpg - 1092.jpg)
│           │       └── labels.txt         # 1,092 lines (27,302 polygon annotations)
│           └── rec/                       # Text Recognition Task
│               ├── train/
│               │   ├── images/            # 8,736 cropped text snippets
│               │   └── labels.txt         # 8,736 word/phrase transcriptions
│               ├── valid/
│               │   ├── images/            # 1,092 cropped text snippets
│               │   └── labels.txt         # 1,092 word/phrase transcriptions
│               └── test/
│                   ├── images/            # 1,092 cropped text snippets
│                   └── labels.txt         # 1,092 word/phrase transcriptions
├── sample_images/                         # 30 curated sample images, annotations, catalog CSV & data dictionary
│   ├── images/                            # 10 train + 10 valid + 10 test sample JPEGs
│   ├── sample_annotations.jsonl           # Ground-truth PaddleOCR polygons matching sample images
│   ├── samples_catalog.csv                # Image metadata, box counts & SHA-256 hashes
│   └── DATA_DICTIONARY.md                 # Schema specification & CC BY 4.0 attribution
└── README.md                              # Dataset documentation (this file)
```

---

## 3. Split Distribution & Statistics

The dataset maintains a canonical **80% / 10% / 10%** split across both detection and recognition tasks:

| Split | Detection Images | Text Regions | Mean Regions/Img | Recognition Images |
|---|---|---|---|---|
| `train` | 8,736 | 224,980 | 25.75 | 8,736 |
| `valid` | 1,092 | 28,475 | 26.08 | 1,092 |
| `test`  | 1,092 | 27,302 | 25.00 | 1,092 |
| **Total** | **10,920** | **280,757** | **25.71** | **10,920** |

---

## 4. Annotation Schema Specifications

### 4.1 Text Detection Format (`det/<subset>/labels.txt`)
Each record is tab-delimited (`\t`):
```text
<relative_image_path>\t[{"transcription": "<text>", "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}, ...]
```
- Coordinates represent absolute pixel values for 4 clockwise vertices: top-left, top-right, bottom-right, and bottom-left.
- 100% of regions are 4-point quadrilaterals.
- 18.9% exhibit non-horizontal perspective tilt or surface curvature.

### 4.2 Text Recognition Format (`rec/<subset>/labels.txt`)
Each record is tab-delimited (`\t`):
```text
<relative_image_path>\t<transcription>
```
- Mapped directly to cropped text region images.
- Vocabulary encompasses 140 unique characters across alphanumeric, punctuation, and multilingual symbols.

---

## 5. Download, Preparation & Manifest Generation Instructions

1. Download the archive `Food Packaging OCR Dataset.zip` (~2.385 GiB) from [Mendeley Data v2](https://data.mendeley.com/datasets/3cpx2fmn3r/2) (`DOI: 10.17632/3cpx2fmn3r.2`).
2. Place the archive in `dataset/raw/Food Packaging OCR Dataset.zip` (excluded from Git).
3. Ensure at least 4 GiB of free disk space is available and extract with Python `zipfile`:
   ```powershell
   python -c "import zipfile; zf = zipfile.ZipFile('dataset/raw/Food Packaging OCR Dataset.zip'); zf.extractall('dataset/raw/extracted')"
   ```
4. Run [notebooks/01_dataset_inspection.ipynb](../notebooks/01_dataset_inspection.ipynb) to validate polygon geometry, EXIF orientation, and split integrity.
5. Run the SHA-256 deduplication and manifest generation cells in [notebooks/02_model_training.ipynb](../notebooks/02_model_training.ipynb) to generate clean `train_manifest_dedup.txt` (`8,727` images after excluding `4` cross-split leaks and `5` intra-train duplicates), `valid_manifest.txt` (`1,092` images), and `test_manifest.txt` (`1,092` images).

For lightweight inspection without downloading the full 2.385 GiB archive, 30 representative sample images with ground-truth annotations and schema documentation are bundled under [dataset/sample_images/](sample_images/DATA_DICTIONARY.md).

---

## 6. Citation and License

- **Dataset Name**: Food Packaging OCR Dataset (Mendeley Data, Version 2)
- **Contributor**: Ghosal, S., et al. (2023)
- **URL**: https://data.mendeley.com/datasets/3cpx2fmn3r/2
- **DOI**: `10.17632/3cpx2fmn3r.2`
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Model Compatibility**: Natively structured for PaddleOCR architectures (`PP-OCRv5_mobile_det`, `PP-OCRv5_mobile_rec`).

---

## 7. Role in LabelGuard AI Architecture

LabelGuard AI does not convert this dataset to YOLO format. Instead, the native PaddleOCR annotations are preserved for fine-tuning a pretrained **PP-OCRv5 Mobile text detection model**. 

High-level statutory compliance fields (such as FSSAI License Number, Net Quantity, MRP, and Expiry Dates) are extracted downstream using deterministic regex and semantic post-processing over the recognized text regions.
