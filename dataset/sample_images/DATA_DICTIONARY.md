# Sample Dataset Data Dictionary & Attribution

This directory contains **30 representative food packaging images** (`10` training, `10` validation, `10` held-out test) bundled for repository reproducibility, documentation, and lightweight CI/integration verification without distributing the full 2.385 GiB dataset archive.

---

## 1. Attribution & License

- **Dataset Name**: Food Packaging OCR Dataset (Mendeley Data, Version 2)
- **Contributor**: Ghosal, S., et al. (2023)
- **URL**: https://data.mendeley.com/datasets/3cpx2fmn3r/2
- **DOI**: `10.17632/3cpx2fmn3r.2`
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)

All sample images and ground-truth polygon records in this folder remain governed by **CC BY 4.0** and preserve the unmodified visual content and polygon labels from the source dataset.

---

## 2. Files in `dataset/sample_images/`

| File / Directory | Description |
|---|---|
| `images/` | 30 JPEG packaging photographs (`train_*.jpg`, `valid_*.jpg`, `test_*.jpg`). |
| `samples_catalog.csv` | Tabular index of image dimensions, EXIF flags, polygon counts, transcriptions, and SHA-256 hashes. |
| `sample_annotations.jsonl` | One JSON object per line preserving native 4-point quadrilateral polygons and UTF-8 transcriptions. |
| `DATA_DICTIONARY.md` | Field specifications and schema documentation (this file). |

---

## 3. Data Dictionary — `samples_catalog.csv`

| Column | Type | Description |
|---|---|---|
| `sample_filename` | `string` | Relative path inside `dataset/sample_images/` (e.g., `images/test_0002.jpg`). |
| `original_split` | `enum` | Canonical source partition (`train`, `valid`, or `test`). |
| `original_filename` | `string` | Filename within the extracted Mendeley dataset split directory. |
| `width_px` | `integer` | Image pixel width after applying EXIF orientation tag `274`. |
| `height_px` | `integer` | Image pixel height after applying EXIF orientation tag `274`. |
| `exif_orientation` | `integer` | Original JPEG EXIF orientation tag (`1` = standard, `6` = 90° CW rotated; e.g., `test_0070.jpg`). |
| `polygon_count` | `integer` | Total annotated quadrilateral text regions in the image. |
| `ignored_region_count` | `integer` | Count of illegible/occluded text regions marked with `###`. |
| `sample_transcriptions` | `string` | First up to six legible transcription tokens separated by `\|`. |
| `sha256` | `string` | 64-character lowercase hexadecimal SHA-256 digest of the image file. |

---

## 4. Data Dictionary — `sample_annotations.jsonl`

Each line is a valid JSON object matching the PaddleOCR detection schema:

| Key | Type | Description |
|---|---|---|
| `sample_filename` | `string` | Relative path to the corresponding sample JPEG. |
| `original_split` | `string` | Source dataset split (`train`, `valid`, `test`). |
| `original_filename` | `string` | Original dataset image filename. |
| `exif_orientation` | `integer` | Source EXIF orientation tag (`1`, `6`, etc.). |
| `width_px` | `integer` | EXIF-normalized image width in pixels. |
| `height_px` | `integer` | EXIF-normalized image height in pixels. |
| `annotations` | `array<object>` | List of polygon records (`{"transcription": string, "points": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], "difficult": bool}`), where coordinates follow clockwise pixel ordering `[top-left, top-right, bottom-right, bottom-left]`. |
