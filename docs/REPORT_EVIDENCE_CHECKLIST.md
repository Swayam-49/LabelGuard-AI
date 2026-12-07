# Academic Report Evidence Checklist: LabelGuard AI

**Project**: LabelGuard AI — Packaging Compliance Assistance System  
**Course**: CSE471 Deep Learning in Computer Vision  
**Document**: Report Evidence & Artifact Acquisition Checklist  
**Date**: November 20, 2026  

This checklist enumerates all screenshots, empirical plots, terminal outputs, configuration files, and quantitative artifacts that must be compiled and preserved for inclusion in the final CSE471 Academic Project PDF Report.

---

## 1. Dataset Samples & Polygon Annotations

- [x] **Sample Packaging Previews with Polygons**:
  - Saved under [evaluation/dataset_inspection/visual_samples/](../evaluation/dataset_inspection/visual_samples).
  - **Horizontal Text**: `horizontal_train_0017.jpg`, `horizontal_train_0030.jpg`, `horizontal_train_0040.jpg`.
  - **Tilted & Rotated Text**: `tilted_train_0003.jpg`, `tilted_train_0007.jpg`, `tilted_train_0016.jpg`.
  - **Dense Nutrition / Ingredient Blocks**: `dense_train_0012.jpg`, `dense_train_0036.jpg`, `dense_train_0058.jpg`.
  - **Difficult Geometry & Extreme Aspect Ratios**: `difficult_train_0004.jpg`, `difficult_train_0076.jpg`, `difficult_test_0070.jpg`.
- [ ] **Figure for Report**: High-resolution 4-panel collage demonstrating text polygons superimposed on diverse packaging shapes (cylinders, pouches, cartons, bottles).

---

## 2. Dataset Distribution & Validation Statistics

- [x] **Tabular Split Summaries**:
  - [evaluation/dataset_inspection/dataset_split_summary.csv](../evaluation/dataset_inspection/dataset_split_summary.csv): Image counts, box totals ($280,757$ polygons), and mean box densities ($25.71$ boxes/image).
  - [evaluation/dataset_inspection/dataset_validation_summary.csv](../evaluation/dataset_inspection/dataset_validation_summary.csv): Verification of zero missing images, zero corrupted files, and zero non-quadrilateral polygons.
- [x] **Deduplication Audit Artifact**:
  - Exact records of SHA-256 cross-split duplicates (`train/4736.jpg` $\leftrightarrow$ `valid/0572.jpg`, `train/7237.jpg` $\leftrightarrow$ `test/0914.jpg`, `train/4744.jpg` & `train/4739.jpg` $\leftrightarrow$ `test/0594.jpg`) and 5 intra-train duplicates.
- [ ] **Histograms / Distribution Plots for Report**:
  - Text box count distribution per packaging image (range: $1$ to $626$).
  - Bounding polygon aspect ratio ($W/H$) distribution.
  - Text region area distribution relative to image area.

---

## 3. Baseline Evaluation Output

- [x] **Baseline Metrics Artifact**:
  - Recorded in [evaluation/baseline_metrics.json](../evaluation/baseline_metrics.json).
  - Validation count: $1,092$ images.
  - Precision: $0.4845087$ ($48.45\%$).
  - Recall: $0.2249420$ ($22.49\%$).
  - H-mean: $0.3072415$ ($30.72\%$).
  - Inference speed: $9.056963$ FPS.
- [ ] **Raw Terminal Output**:
  - Screenshot and text transcript of the Colab execution log for `tools/eval.py` on `PP-OCRv5_mobile_det_pretrained.pdparams`.

---

## 4. Smoke-Test Training Output

- [ ] **Smoke-Test Terminal Log**:
  - Console log from the Colab smoke-test execution on a small subset (e.g., 20 images, 2 epochs) to verify forward and backward graph construction without CUDA out-of-memory errors.
  - Recorded batch processing speed, gradient stability, and GPU memory usage.

---

## 5. Training & Validation Convergence Curves

- [ ] **Multi-Task Loss Convergence Plot**:
  - Plot tracking loss vs. epoch across the complete fine-tuning run:
    - Probability map Dice Loss.
    - Threshold map Binary Cross-Entropy (BCE) Loss with Online Hard Example Mining (OHEM).
    - Total composite DBLoss.
- [ ] **Validation Metric Progression**:
  - Plot tracking validation Precision, Recall, and $H\text{-mean}$ evaluated at the close of every epoch.
  - Highlight indicating the optimal checkpoint selection (`best_accuracy.pdparams`).
- [ ] **Learning Rate Schedule Plot**:
  - Visualization of the Cosine Annealing learning rate schedule across warmup and decay phases.

---

## 6. Final Evaluation Metrics & Model Comparison

- [ ] **Pretrained Baseline vs. Fine-Tuned Model Comparison Table**:
  - Tabular comparison on the validation split ($1,092$ images) showing:
    - Pretrained Precision vs. Fine-Tuned Precision.
    - Pretrained Recall vs. Fine-Tuned Recall.
    - Pretrained H-mean ($30.72\%$) vs. Fine-Tuned H-mean ($\Delta H\text{-mean}$).
    - Processing throughput (FPS on NVIDIA T4).
- [ ] **Final Held-Out Test Split Metrics**:
  - Strictly held-out test evaluation results ($1,092$ unseen images) for `best_accuracy.pdparams`.
- [ ] **Inference Latency Breakdown**:
  - Benchmark table measuring preprocessing, network forward pass, and DB post-processing latencies on CPU vs. GPU.

---

## 7. Test Predictions with Annotated Text Polygons

- [ ] **Qualitative Side-by-Side Comparison Figures**:
  - Visual panel contrasting:
    1. Ground-truth annotated packaging image.
    2. Baseline pretrained model predictions (highlighting false negatives on dense/curved text).
    3. Fine-tuned model predictions (demonstrating recovered packaging declarations).
  - Include representative packaging categories:
    - Cylindrical beverage can (curvilinear text).
    - Flexible snack pouch (wrinkles, reflection, tilted text).
    - Transparent bottle with liquid background.
    - Dense multi-lingual carton with ingredients and nutrition table.

---

## 8. Frontend Inspection Interface Screenshots

- [ ] **Initial Workspace Screen**:
  - Screenshot of the clean LabelGuard UI with header status pill (`API Connected`) and drag-and-drop dropzone.
- [ ] **Staged Images State**:
  - Screenshot showing multiple packaging images selected, thumbnail previews, file size indicators, and removal buttons.
- [ ] **Upload & Validation In-Progress State**:
  - Screenshot of active upload button with loading spinner and disabled interactions.
- [ ] **Inspection Receipt Screen**:
  - Screenshot displaying generated `inspection_id`, verification status badge, timestamp, and the detailed image asset table ($W \times H\text{ px}$, MIME type, storage ID).
- [ ] **Client Validation Alert**:
  - Screenshot displaying feedback banner for disallowed extensions or oversized files.

---

## 9. Actual OCR & Recognition Output

- [ ] **Bounding Polygon to Character Recognition Stream**:
  - Raw JSON/text output showing localized bounding coordinates matched to recognized text strings for a sample packaging label.
  - Character recognition confidence scores per line.

---

## 10. Inspection Findings & Compliance Rule Evaluation

- [ ] **Semantic Field Extraction Visual**:
  - Annotated diagram linking recognized text lines to parsed statutory entities:
    - `FSSAI License Number`: `10012011000123` (Format valid).
    - `MRP`: `Rs. 45.00 (Incl. of all taxes)`.
    - `Net Quantity`: `250 g`.
    - `Date of Packaging`: `15/10/2026`.
    - `Best Before`: `6 Months from Packaging`.
- [ ] **Compliance Rule Audit Table**:
  - Example compliance audit result table illustrating detected items, pass/fail status, and statutory warnings.

---

## 11. Generated PDF Inspection Audit Report

- [ ] **Exported PDF Audit Report**:
  - High-resolution capture of the complete generated PDF report containing:
    - Header with inspection identifier, date, and product thumbnail.
    - Localized label detection overlay image.
    - Extracted statutory declaration table.
    - Compliance rule checklist.
    - Formal disclaimer noting tool provides assistance rather than legal certification.

---

## 12. GitHub Repository & Deployment Evidence

- [ ] **Repository Structure & Commit History**:
  - Clean GitHub repository page with repository tree, README documentation, and verified commit log.
- [ ] **Service Execution Evidence**:
  - Terminal screenshots showing FastAPI ASGI server running on `127.0.0.1:8000`.
  - Terminal screenshot of Vite dev server running on `localhost:5173`.
- [ ] **Automated Test Run Evidence**:
  - Terminal screenshot of `pytest tests -v` passing 8/8 tests with zero failures.
  - Terminal screenshot of `npm run build` passing type check and Vite bundling.
