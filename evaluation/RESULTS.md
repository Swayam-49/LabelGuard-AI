# LabelGuard AI — Experimental Results & Evaluation Evidence

**Course**: CSE471 — Deep Learning in Computer Vision  
**Task Evaluated**: Arbitrary-Shape Packaging Text Detection (`PP-OCRv5_mobile_det`)  
**Evaluation Date**: December 7, 2026  

> **Scope & Metric Interpretation Notice**: All quantitative metrics below (`Precision`, `Recall`, `H-mean`, `FPS`) evaluate **polygon text detection (`DetMetric`)** on the *Food Packaging OCR Dataset* inside Google Colab. Text detection `H-mean` measures how accurately predicted bounding quadrilaterals match ground-truth text polygons; it does **not** measure end-to-end OCR text transcription accuracy, regulatory field extraction accuracy, or legal compliance verification.

---

## 1. Experiment Overview & Dataset Protocol

LabelGuard AI fine-tuned the official **PaddleOCR `PP-OCRv5_mobile_det`** architecture on retail packaging photography characterized by curved containers, glossy reflections, tilted orientations, and dense nutrition/ingredient text panels.

### Dataset Partitions
- **Source**: *Food Packaging OCR Dataset* (Mendeley Data v2, DOI `10.17632/3cpx2fmn3r.2`, CC BY 4.0).
- **SHA-256 Deduplication**: Before training, cross-split duplicates (`train/4736.jpg` ↔ `valid/0572.jpg`, `train/7237.jpg` ↔ `test/0914.jpg`, `train/4744.jpg` & `train/4739.jpg` ↔ `test/0594.jpg`) and 5 intra-train duplicates were excluded via manifest generation without modifying the original raw dataset.
- **Partitions Evaluated**:
  - **Training (Deduplicated)**: `8,727` images (`manifests/train_manifest_dedup.txt`)
  - **Validation Split**: `1,092` images (`manifests/valid_manifest.txt`)
  - **Held-Out Test Split**: `1,092` images (`manifests/test_manifest.txt`, evaluated strictly after training)

---

## 2. Verified Architecture & Training Configuration

All training and evaluation parameters recorded below come directly from the supplied YAML configurations ([finetuned_validation_config.yml](finetuned_validation_config.yml), [finetuned_test_config.yml](finetuned_test_config.yml), [pretrained_test_config.yml](pretrained_test_config.yml)) and [pretrained_test(1).log](pretrained_test(1).log):

| Component / Parameter | Verified Value |
|---|---|
| **Model Name / Algorithm** | `PP-OCRv5_mobile_det` (`DB` / Differentiable Binarization) |
| **Backbone** | `PPLCNetV3` (`scale: 0.75`, `det: true`) |
| **Neck** | `RSEFPN` (`out_channels: 96`, `shortcut: true`) |
| **Head** | `DBHead` (`k: 50`, `fix_nan: true`) |
| **Loss** | `DBLoss` (`DiceLoss`, `balance_loss: true`, `alpha: 5`, `beta: 10`, `ohem_ratio: 3`) |
| **Post-Processing** | `DBPostProcess` (`thresh: 0.3`, `box_thresh: 0.6`, `max_candidates: 1000`, `unclip_ratio: 1.5`) |
| **Fine-Tuning Schedule** | `epoch_num: 3`, `eval_batch_step: [0, 2182]`, `save_epoch_step: 1` |
| **Optimizer & LR** | `Adam` (`beta1: 0.9`, `beta2: 0.999`, `L2: 5.0e-05`), `Cosine` LR `0.0001`, `warmup_epoch: 1` |
| **Batch Size / Input Shape** | `batch_size_per_card: 4` (train), `1` (eval), train crop `[3, 640, 640]` |
| **Train Augmentations** | `CopyPaste`, `IaaAugment` (`Fliplr p=0.5`, `Affine rotate=[-10, 10]`, `Resize [0.5, 3]`), `EastRandomCropData (640x640)`, `MakeBorderMap`/`MakeShrinkMap` (`shrink_ratio: 0.4`) |
| **Checkpoint Evaluated** | `/content/drive/MyDrive/LabelGuard-AI/output/finetune_3epochs/best_accuracy` |
| **Evaluation Runtime** | Google Colab NVIDIA T4 GPU (`paddle 3.0.0-beta2`, Compute Capability `7.5`, Driver `13.0`, CUDA `12.3`, cuDNN `9.0`) |

---

## 3. Quantitative Benchmark Results (`PP-OCRv5_mobile_det`)

All numbers below match the supplied Colab JSON outputs and evaluation log verbatim ([baseline_metrics.json](baseline_metrics.json), [pretrained_test.json](pretrained_test.json), [finetuned_validation.json](finetuned_validation.json), [finetuned_test.json](finetuned_test.json)):

### 3.1 Validation Split (`n = 1,092` Images)

| Model | Precision | Recall | H-mean ($F_1$) | Throughput (FPS) |
|---|---|---|---|---|
| **Pretrained Baseline** (`PP-OCRv5_mobile_det_pretrained.pdparams`) | `0.484509` (`48.45%`) | `0.224942` (`22.49%`) | `0.307242` (`30.72%`) | `9.06` |
| **Fine-Tuned (3 Epochs, `best_accuracy`)** | **`0.666564` (`66.66%`)** | **`0.610255` (`61.03%`)** | **`0.637168` (`63.72%`)** | **`9.29`** |
| **Absolute Change ($\Delta$)** | **`+0.182055` (`+18.21 pp`)** | **`+0.385313` (`+38.53 pp`)** | **`+0.329927` (`+32.99 pp`)** | **`+0.24 FPS`** |

### 3.2 Held-Out Test Split (`n = 1,092` Unseen Images)

| Model | Precision | Recall | H-mean ($F_1$) | Throughput (FPS) |
|---|---|---|---|---|
| **Pretrained Baseline** (`PP-OCRv5_mobile_det_pretrained.pdparams`) | `0.488802` (`48.88%`) | `0.238478` (`23.85%`) | `0.320560` (`32.06%`) | `8.79` |
| **Fine-Tuned (3 Epochs, `best_accuracy`)** | **`0.636779` (`63.68%`)** | **`0.597881` (`59.79%`)** | **`0.616717` (`61.67%`)** | **`8.63`** |
| **Absolute Change ($\Delta$)** | **`+0.147977` (`+14.80 pp`)** | **`+0.359403` (`+35.94 pp`)** | **`+0.296157` (`+29.62 pp`)** | **`-0.16 FPS`** |

### 3.3 Key Quantitative Observations
1. **Substantial Recall Recovery**: Domain fine-tuning for just 3 epochs more than doubled recall on both splits (`22.49%` → `61.03%` on validation, `23.85%` → `59.79%` on held-out test), recovering curved headers, oblique side-panel text, and small ingredient/declaration blocks missed by the generic pretrained detector.
2. **Simultaneous Precision Gain**: Precision also improved substantially (`+18.21 pp` validation, `+14.80 pp` test), raising overall H-mean from `0.3072` to `0.6372` (validation, **2.07× baseline**) and `0.3206` to `0.6167` (held-out test, **1.92× baseline**).
3. **Generalization Across Splits**: Held-out test H-mean (`61.67%`) closely tracks validation H-mean (`63.72%`, a small `2.05 pp` gap), indicating no severe overfitting under the deduplicated split design.
4. **Throughput Parity**: Because architecture (`PPLCNetV3_x0_75` + `RSEFPN` + `DBHead`) and `DBPostProcess` thresholds remained identical, GPU inference speed stayed virtually constant (~`8.6–9.3` FPS on NVIDIA T4).

---

## 4. Visual Comparison Figures

High-resolution publication figures generated strictly from verified JSON/log values:
- **Validation & Test Metric Comparison**: [validation_vs_test_comparison.png](figures/validation_vs_test_comparison.png) | [validation_vs_test_comparison.svg](figures/validation_vs_test_comparison.svg)
- **Absolute Improvements & T4 GPU Throughput**: [metric_gains_and_throughput.png](figures/metric_gains_and_throughput.png) | [metric_gains_and_throughput.svg](figures/metric_gains_and_throughput.svg)

![Pretrained vs. Fine-Tuned Validation and Test Comparison](figures/validation_vs_test_comparison.png)

![Fine-Tuning Absolute Gains and GPU Throughput](figures/metric_gains_and_throughput.png)

---

## 5. Qualitative Side-by-Side Prediction Visualizations (Held-Out Test Split)

Genuine CPU inference outputs comparing the official pretrained `PP-OCRv5_mobile_det` weights against the locally exported fine-tuned custom detector (`models/custom_ppocrv5_mobile_det/`) on four identical, unseen held-out test photographs ([prediction_summary.json](visualizations/prediction_summary.json)):

![Qualitative Side-by-Side Detection Comparison](figures/pretrained_vs_finetuned_predictions.png)

| Held-Out Test Image | Packaging Surface Type | GT Polygons (`test_manifest.txt`) | Pretrained Detected | Fine-Tuned Detected | Individual 3-Panel Visualization |
|---|---|---|---|---|---|
| `0002.jpg` (`400x314`) | Curved cottage cheese tub | `26` | `14` (`4,523.76 ms`) | **`28`** (`8,201.40 ms`) | [test_0002_comparison.png](visualizations/test_0002_comparison.png) |
| `0021.jpg` (`394x400`) | Circular lid & neck declarations | `46` | `21` (`5,923.53 ms`) | **`29`** (`7,954.65 ms`) | [test_0021_comparison.png](visualizations/test_0021_comparison.png) |
| `0026.jpg` (`400x315`) | Dense nutrition & ingredients tub lid | `135` | `9` (`2,940.57 ms`) | **`36`** (`10,699.12 ms`) | [test_0026_comparison.png](visualizations/test_0026_comparison.png) |
| `0070.jpg` (`225x400`) | Glossy sriracha sauce bottle | `18` | `6` (`2,647.47 ms`) | **`23`** (`4,212.27 ms`) | [test_0070_comparison.png](visualizations/test_0070_comparison.png) |

**Qualitative Findings**:
- On `0002.jpg`, the pretrained baseline missed the curved `"TRADER JOE'S"` top header and side-wall nutrition sentences, whereas the fine-tuned detector recovered both.
- On `0026.jpg`, the pretrained baseline dropped nearly the entire curved ingredient paragraph (`9` total detections), while the fine-tuned detector localized lines across the full curved ingredient block (`36` line-level detections vs. `135` mostly word-level GT boxes).
- On `0070.jpg`, the fine-tuned model recovered `"NET WT. 28 OZ. (793g)"` at the curved bottom perimeter and diagonal `"SRIRACHA"` lettering missed by pretrained (`23` vs `6` boxes).

*(End-to-end CPU API execution comparison across both detection and `PP-OCRv5_mobile_rec` recognition is recorded separately in [detector_comparison.json](detector_comparison.json): `49` vs `104` localized regions and `23.68 s` vs `39.93 s` total CPU pipeline latency across four test photos.)*

---

## 6. Preserved Evidence & Separately Stored Colab Artifacts

All supplied evaluation files remain unaltered in [evaluation/](.):
- [baseline_metrics.json](baseline_metrics.json)
- [pretrained_test(1).log](pretrained_test(1).log) & [pretrained_test.json](pretrained_test.json)
- [pretrained_test_config.yml](pretrained_test_config.yml)
- [finetuned_validation.json](finetuned_validation.json) & [finetuned_validation_config.yml](finetuned_validation_config.yml)
- [finetuned_test.json](finetuned_test.json) & [finetuned_test_config.yml](finetuned_test_config.yml)
- [EVIDENCE_README.txt](EVIDENCE_README.txt)

**Remaining Artifacts Not Bundled in Local Upload** (as documented in [EVIDENCE_README.txt](EVIDENCE_README.txt)):
1. **Full Multi-Epoch Training Stdout Log (`train.log`)**: Preserved separately on Google Drive (`epoch_num: 3` loss/step progression); consequently, training loss curves are intentionally omitted rather than reconstructed or fabricated.
2. **Executed Final Google Colab Notebook**: Saved separately on Google Drive (the local [02_model_training.ipynb](../notebooks/02_model_training.ipynb) retains the clean unexecuted template).
3. **Dynamic Checkpoint Weights (`best_accuracy.pdparams`)**: Stored separately on Google Drive (`/content/drive/MyDrive/LabelGuard-AI/output/finetune_3epochs/best_accuracy`), while the static exported inference weights deployed in the application are preserved verbatim at [models/custom_ppocrv5_mobile_det/](../models/custom_ppocrv5_mobile_det).

---

## 7. Methodological Limitations

1. **Detection Granularity vs. Ground Truth**: The fine-tuned detector often merges adjacent horizontal tokens into phrase/line polygons (e.g., `0026.jpg` `36` line boxes vs. `135` word-level GT boxes), which explains part of the precision ceiling (`63.68%`) under strict IoU polygon matching (`DetMetric`) even when text content is visually well-covered.
2. **Remaining Tiny / Ultra-Dense Text Misses**: While fine-tuning raised recall from `23.85%` to `59.79%`, roughly `40%` of ground-truth polygons on extreme curved edges, low-contrast glare, or ultra-dense micro-print remain challenging with a `3`-epoch `PPLCNetV3_x0_75` budget.
3. **End-to-End CPU Latency Trade-off**: Localizing ~2× more text boxes per image increases downstream CPU text-recognition passes (`PP-OCRv5_mobile_rec`), doubling end-to-end CPU API latency compared with the sparser pretrained detector.
4. **Non-Text Pictorial Emblems**: Mandatory FSSAI logo graphics and Veg/Non-Veg symbols fall outside text-detection training and require a separate emblem classifier.
