# Model Training & Experiment Plan: LabelGuard AI

**Project**: LabelGuard AI — Packaging Compliance Assistance System  
**Academic Course**: CSE471 Deep Learning in Computer Vision  
**Document**: Experiment Design, Architecture Specifications, and Reproducibility Protocol  
**Date**: November 20, 2026  
**Status**: Ready for Execution in Google Colab  

---

## 1. Executive Summary & Objective

LabelGuard AI requires a robust, real-time packaging text detector capable of localizing text fields on complex, non-planar packaging surfaces (cylindrical cans, bottles, flexible pouches, beverage cartons) across varied lighting and rotation conditions.

This document formalizes the training plan for fine-tuning the official **PaddleOCR PP-OCRv5 Mobile Detection Model (`PP-OCRv5_mobile_det`)** on the curated Food Packaging OCR Dataset. 

### Core Architectural Decisions
- **No Hand-Written Imitations**: Training utilizes the official PaddleOCR repository codebase directly (`tools/train.py`, `tools/eval.py`, `tools/export_model.py`).
- **No YOLO Format Conversion**: The native 4-point quadrilateral annotations are preserved intact. Arbitrary non-orthogonal quadrilaterals resulting from packaging curvature and perspective projection are modeled directly via Differentiable Binarization (DBNet).
- **Strict Data Hygiene**: SHA-256 deduplication eliminates cross-split data leakage and intra-training redundancy without modifying original dataset files.
- **Fair Scientific Evaluation**: Pretrained baseline and fine-tuned checkpoints are evaluated on the exact same validation split; the test split is held out and evaluated strictly once after model selection.

---

## 2. Model Architecture & Official Configuration

### Architecture Specification (`PP-OCRv5_mobile_det`)
- **Model Type**: Text Detection (`det`)
- **Algorithm**: Differentiable Binarization (`DBNet`)
- **Backbone**: `PPLCNetV3` (Scale: `0.75`, lightweight edge-optimized mobile backbone)
- **Neck**: Residual Squeeze-and-Excitation Feature Pyramid Network (`RSEFPN`, `out_channels=96`, `shortcut=True`)
- **Head**: `DBHead` (Binarization threshold $k=50$, `fix_nan=True`)
- **Loss Function**: `DBLoss` (Multi-task balance loss: Dice Loss on probability maps, Binary Cross-Entropy on threshold maps, OHEM ratio 3, $\alpha=5$, $\beta=10$)
- **Post-Processing**: `DBPostProcess` (Binarization threshold $0.3$, box threshold $0.6$, max candidates $1000$, unclip expansion ratio $1.5$)
- **Primary Metric**: $H\text{-mean}$ ($F_1$-score of polygon detection)

### Official Upstream References
- **Repository URL**: `https://github.com/PaddlePaddle/PaddleOCR.git`
- **Verified Commit Hash**: `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`
- **Official Base Config**: `configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml`
- **Pretrained Checkpoint URL**: `https://paddleocr.bj.bcebos.com/pretrained/PPLCNetV3_x0_75_ocr_det.pdparams`
- **Pretrained Checkpoint Size**: `20,103,839` bytes (~19.17 MB)
- **Pretrained Checkpoint SHA-256**: `92825c8c7b590c8d7ee4b782a431def0e9b77f9ff0d8ac2a24a5af1a40497607`

---

## 3. Dataset Deduplication & Partitioning Protocol

The extracted dataset at `dataset/raw/extracted/Food Packaging OCR Dataset/` contains 8,736 training images, 1,092 validation images, and 1,092 test images.

### SHA-256 Deduplication Results

| Category | Pair Details | Action Taken |
|---|---|---|
| **Cross-Split Duplicate (Train $\leftrightarrow$ Valid)** | `train/4736.jpg` $\leftrightarrow$ `valid/0572.jpg` | Exclude `train/4736.jpg` from training |
| **Cross-Split Duplicate (Train $\leftrightarrow$ Test)** | `train/7237.jpg` $\leftrightarrow$ `test/0914.jpg` | Exclude `train/7237.jpg` from training |
| **Cross-Split Duplicate (Train $\leftrightarrow$ Test)** | `train/4744.jpg` and `train/4739.jpg` $\leftrightarrow$ `test/0594.jpg` | Exclude both `train/4744.jpg` and `train/4739.jpg` |
| **Intra-Train Redundant Copies** | `4737.jpg`, `4741.jpg`, `4742.jpg`, `4743.jpg`, `4745.jpg` | Exclude redundant copies, retain primary representative |

### Clean Dataset Partitions for Training
- **Training Set (Deduplicated)**: **8,727 images** (9 images excluded: 4 cross-split leaks + 5 intra-train duplicates).
- **Validation Set**: **1,092 images** (100% preserved, completely unchanged).
- **Test Set (Held-out)**: **1,092 images** (100% preserved, reserved for single final evaluation).
- **Execution Mechanism**: Dedicated manifest files (`manifests/train_manifest_dedup.txt`, `manifests/valid_manifest.txt`, `manifests/test_manifest.txt`) are generated without modifying original files.

---

## 4. Experiment Hyperparameters & Resource Allocation

### Hyperparameter Budget
- **Optimizer**: Adam ($\beta_1=0.9, \beta_2=0.999$, L2 regularizer factor $5.0 \times 10^{-5}$)
- **Learning Rate Schedule**: Cosine Annealing with Warmup
  - Initial Learning Rate: $0.001$
  - Warmup Epochs: 2
- **Epoch Budget**: 15–20 epochs (sufficient for fine-tuning a converged pretrained detector on 8,727 domain images)
- **Batch Size per Card**: 8 (adaptive down to 4 if GPU VRAM $< 12\text{ GB}$)
- **Data Loaders**: 4 worker processes
- **Training Augmentations**:
  - Horizontal flip ($p=0.5$)
  - Random affine rotation ($-10^\circ$ to $+10^\circ$)
  - Aspect-preserving random crop ($640 \times 640$)
  - Vatti polygon shrinking (shrink ratio $0.4$, threshold bounds $[0.3, 0.7]$)
- **Validation Frequency**: Evaluated at the end of every epoch; best checkpoint saved automatically based on validation $H\text{-mean}$.

### Colab Resource Verification Protocol
Before initiating training, the notebook asserts:
1. Active GPU presence (`paddle.is_compiled_with_cuda() == True`).
2. Free GPU VRAM $\ge 8\text{ GB}$ (standard Google Colab Nvidia T4 / V100 / A100 / L4).
3. Free disk space on Colab runtime $\ge 15\text{ GB}$.

---

## 5. Evaluation Protocol & Scientific Reporting

```
[ Baseline Evaluation ]
Pretrained Weights -> Evaluate on Validation Split (1,092 images)
  ├── Baseline Precision
  ├── Baseline Recall
  └── Baseline H-mean
           │
           ▼
[ Fine-Tuning Phase (15-20 Epochs) ]
Trained on 8,727 Clean Images -> Evaluated every epoch on Validation Split
  └── Save Checkpoints: latest.pdparams, best_accuracy.pdparams
           │
           ▼
[ Model Selection ]
Select Checkpoint with Highest Validation H-mean
           │
           ▼
[ Final Held-Out Evaluation ]
Best Checkpoint -> Evaluate STRICTLY ONCE on Test Split (1,092 images)
  ├── Test Precision
  ├── Test Recall
  └── Test H-mean
           │
           ▼
[ Comparative Reporting & Model Export ]
Compare Pretrained vs Fine-Tuned (Delta H-mean)
Export Static Inference Model: inference.pdmodel, inference.pdiparams
```

### Metrics Tracked
- **Precision ($P$)**: Ratio of correctly predicted text regions to total detected regions:
  $$P = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
- **Recall ($R$)**: Ratio of detected ground-truth text regions to total labeled regions:
  $$R = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
- **H-mean ($F_1$)**: Harmonic mean of Precision and Recall:
  $$H\text{-mean} = 2 \cdot \frac{P \cdot R}{P + R}$$

---

## 6. Regulatory Limitations & Scope Boundary

1. **Generic Text vs Semantic Entities**:
   This model detects **text regions regardless of semantic meaning**. It does not output semantic class labels such as `mrp`, `expiry_date`, or `net_quantity`.
2. **Indian Statutory Graphics**:
   Statutory Indian packaging symbols (such as the FSSAI emblem, green vegetarian square-dot symbol, and brown non-vegetarian symbol) are non-textual pictorial emblems. They are not detected by this OCR text detector and require a complementary image classifier or lightweight object detector.
3. **No Overclaiming**:
   Academic reporting must clearly distinguish generic text localization benchmark accuracy from complete Indian regulatory compliance verification. High-level compliance requires downstream character recognition (CRNN/SVTR) and deterministic regex rule parsing.
