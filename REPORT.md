# Project Report: Medical Image Triage with Explainability

> **Safety Disclaimer:** This system is an academic research and learning prototype only. It is not a medical device and must **not** be used for clinical diagnosis, medical decision-making, or patient care. Only public, de-identified datasets are used.

---

## 1. Abstract
Radiology and dermatology services face large diagnostic backlogs where urgent cases can wait in the same queue as routine ones. This project presents an end-to-end, explainable deep-learning triage system supporting three clinical tasks:
1. **Chest X-Ray Pneumonia** (`NORMAL` vs. `PNEUMONIA`)
2. **Chest X-Ray Tuberculosis** (`NORMAL` vs. `TUBERCULOSIS`)
3. **7-Class Skin Lesion Classification** (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc` on HAM10000)

The system fine-tunes a pretrained **DenseNet-121** using a two-stage transfer learning schedule, prevents data leakage via **patient-level and lesion-level splitting**, calibrates output probabilities via **Temperature Scaling**, estimates predictive uncertainty with **Monte Carlo (MC) Dropout**, ranks cases into **URGENT / REVIEW / ROUTINE** priorities, and provides visual explanations using **Grad-CAM**, **Grad-CAM++**, and **Score-CAM** in an interactive **Streamlit** web application.

---

## 2. Problem Statement & Objectives
- **Problem:** High-volume imaging queues delay urgent findings (e.g., pneumonia, tuberculosis, melanoma). Furthermore, standard deep-learning classifiers are often poorly calibrated, lack uncertainty awareness, and act as "black boxes."
- **Objectives:**
  1. Fine-tune a pretrained `DenseNet-121` (with `ResNet-50` and `EfficientNet-B0` ablation support) on public medical imaging datasets.
  2. Handle severe class imbalance and eliminate data leakage via patient/lesion-level splits.
  3. Calibrate probabilities (Temperature Scaling) and flag uncertain predictions for human review (MC Dropout abstention).
  4. Rank cases by clinical urgency (`URGENT`, `REVIEW`, `ROUTINE`) using validation-tuned thresholds that prioritize high sensitivity.
  5. Explain predictions with `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` heatmaps.
  6. Deliver an interactive web demo (`app.py`) with a visible safety disclaimer.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Input Image (Chest X-Ray / Dermoscopy)"] --> B["Modality-Aware Preprocessing & Normalization"]
    B --> C["DenseNet-121 (MC Dropout, T=15 passes)"]
    C --> D["Temperature Scaling (Logits / T)"]
    D --> E["Calibrated Probabilities + Predictive Entropy"]
    E --> F{"Triage Logic"}
    F -->|"High Urgent Risk"| G["URGENT"]
    F -->|"Borderline or High Entropy"| H["REVIEW (Abstain)"]
    F -->|"Low Risk & Low Entropy"| I["ROUTINE"]
    C --> J["Grad-CAM / Grad-CAM++ / Score-CAM"]
    J --> K["Heatmap Overlay + Streamlit UI"]
```

---

## 4. Datasets & Leak-Free Splitting

| Task | Dataset | Classes | Split Unit | Split Strategy |
|---|---|---|---|---|
| **Pneumonia** (`pneumonia`) | Kaggle Chest X-Ray Pneumonia | 2 (`NORMAL`, `PNEUMONIA`) | `patient_id` | Merge official `train/` + `val/`, split 85/15 train/val by patient; held-out `test/` (624 images) |
| **Tuberculosis** (`tb`) | TB Chest X-Ray Database (NIH/NLM) | 2 (`NORMAL`, `TUBERCULOSIS`) | `patient_id` | 70% train / 15% val / 15% test via `GroupShuffleSplit` |
| **Skin Lesions** (`skin`) | HAM10000 (10,015 images) | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | `lesion_id` | 70% train / 15% val / 15% test via `GroupShuffleSplit` |

- Random seeds are fixed (`SEED = 42`), and all split assignments are saved to CSV files under `splits/` (`train.csv`, `val.csv`, `test.csv`) to guarantee reproducibility and zero patient/lesion overlap.

---

## 5. Methodology

### 5.1 Preprocessing & Augmentation
All images are resized to `224x224` at evaluation time and normalized identically using ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`):
- **Chest X-Ray (`pneumonia`, `tb`):** Converted to 3-channel grayscale; training uses `Resize(256, 256)`, `RandomCrop(224)`, `RandomRotation(10°)`, `ColorJitter(brightness=0.2, contrast=0.2)`, and optional CLAHE. **Horizontal flips are explicitly excluded** because thoracic anatomy is asymmetric.
- **Dermoscopy (`skin`):** Training uses `Resize(256, 256)`, `RandomCrop(224)`, `RandomHorizontalFlip()`, `RandomVerticalFlip()`, `RandomRotation(20°)`, `ColorJitter(0.2, 0.2, 0.2, 0.05)`, and optional DullRazor-style morphological hair removal.

### 5.2 Imbalance Handling
- **Inverse-frequency class weights** are used in `CrossEntropyLoss` (with optional `FocalLoss`, $\gamma = 2.0$, and optional `WeightedRandomSampler` for HAM10000 where nevus `nv` is ~67% of samples).

### 5.3 Model & Two-Stage Training (`src/train.py`)
- **Architecture:** `DenseNet-121` (`DenseNet121_Weights.DEFAULT`) with `Dropout(p=0.2)` + `Linear(1024, num_classes)`.
- **Stage 1 (Head Warmup):** Freeze `model.features`, train classifier head for 3 epochs (`AdamW`, `lr = 1e-3`).
- **Stage 2 (Full Fine-Tuning):** Unfreeze all layers, train up to 20 epochs (`AdamW`, `lr = 1e-4`, `weight_decay = 1e-4`, `CosineAnnealingLR`, mixed precision `AMP`, early stopping with `patience = 5`). Checkpoints are selected strictly by **best validation macro-AUROC** rather than accuracy.

### 5.4 Calibration, Uncertainty & Triage (`src/calibration.py`, `src/triage.py`)
- **Temperature Scaling:** A scalar temperature $T$ is fit on validation logits by minimizing negative log-likelihood (`LBFGS`).
- **MC Dropout:** 15 stochastic forward passes with dropout enabled estimate mean calibrated probabilities and predictive entropy $H(p) = -\sum_c p_c \log p_c$.
- **Triage Tiers:**
  - **URGENT:** Sum of urgent-class probabilities $\ge \text{urgent\_threshold}$ (tuned on validation data for high sensitivity).
  - **REVIEW:** Urgent-class probability $\ge \text{review\_threshold}$ OR predictive entropy $\ge \text{entropy\_abstain\_threshold}$ (model abstains and flags for human review).
  - **ROUTINE:** Low urgent-class probability and low uncertainty.

### 5.5 Visual Explainability (`src/explainability.py`)
- Uses `pytorch-grad-cam` targeting `model.features[-1]` (the final convolutional block of `DenseNet-121`).
- Supports **Grad-CAM**, **Grad-CAM++**, and **Score-CAM** comparisons, and automatically generates a `gradcam_gallery.png` showcasing correct, incorrect, and uncertain test predictions.

---

## 6. Experimental Results

All metrics below were measured on held-out test sets using `python -m src.evaluate`:

### 6.1 Summary Table

| Metric | Pneumonia (`n = 624`) | Tuberculosis (`n = 630`) | Skin Lesions (`n = 1,494`) |
|---|---|---|---|
| **Best Val AUROC** | `0.9988` (Stage 2 Ep. 8) | `1.0000` (Stage 2 Ep. 5) | `0.9490` (Stage 2 Ep. 9) |
| **Test AUROC (Macro)** | **0.9856** | **0.9999** | **0.9454** |
| **Sensitivity (Recall)** | **96.67%** | **99.02%** | **73.55%** (Macro) / **78.61%** (Melanoma) |
| **Specificity** | **90.60%** | **100.00%** | **94.34%** (Macro) |
| **Precision** | 94.49% | 100.00% | 55.59% (Macro) |
| **F1 Score** | 95.56% | 99.51% | 59.79% (Macro) |
| **Accuracy** | 94.39% | 99.84% | 65.73% |
| **Temperature ($T$)** | `1.2910` | `0.7295` | `1.3201` |
| **ECE (Before → After)** | `0.0300` → `0.0195` | `0.0011` → `0.0018` | `0.1683` → `0.1028` |

### 6.2 Confusion Matrices & Triage Distribution
- **Pneumonia (`n = 624`):** Confusion matrix `[[212 TN, 22 FP], [13 FN, 377 TP]]`. Triage breakdown: `URGENT = 380`, `REVIEW = 42` (`40` abstained), `ROUTINE = 202`.
- **Tuberculosis (`n = 630`):** Confusion matrix `[[528 TN, 0 FP], [1 FN, 101 TP]]`. Triage breakdown: `URGENT = 99`, `REVIEW = 2` (`0` abstained), `ROUTINE = 529`.
- **Skin Lesions (`n = 1,494`):** Per-class AUROC: `akiec = 0.9465`, `bcc = 0.9743`, `bkl = 0.8852`, `df = 0.9936`, `mel = 0.8753`, `nv = 0.9440`, `vasc = 0.9989`. Triage breakdown: `URGENT = 580`, `REVIEW = 451`, `ROUTINE = 463` (`829` abstained).

### 6.3 Generated Evaluation Artifacts
- **Pneumonia (`outputs/`):** `confusion_matrix.png`, `roc_pr_curves.png`, `reliability_diagram.png`, `gradcam_gallery.png`, `evaluation_summary.json`
- **Tuberculosis (`outputs/tb/`):** `confusion_matrix.png`, `roc_pr_curves.png`, `reliability_diagram.png`, `gradcam_gallery.png`, `evaluation_summary.json`
- **Skin Lesions (`outputs/skin/`):** `confusion_matrix.png`, `roc_pr_curves.png`, `reliability_diagram.png`, `gradcam_gallery.png`, `evaluation_summary.json`

---

## 7. Automated Testing
Unit and end-to-end integration tests in [tests/test_pipeline.py](tests/test_pipeline.py) verify:
- Patient ID parsing (`parse_patient_id`) and leak-free `patient_id` / `lesion_id` splitting.
- Modality-specific transforms (no horizontal flips on X-rays; flips enabled on skin lesions).
- Temperature scaling, ECE computation, MC Dropout, and multi-class triage logic.
- Grad-CAM overlay generation and full end-to-end training + evaluation smoke tests across all three tasks (`7 passed in 40.41s`).

---

## 8. Limitations, Risks & Ethics
- **Shortcut Learning:** Models can exploit hospital text markers, borders, rulers, or scanner artifacts rather than true pathology; Grad-CAM review is required to detect spurious correlations.
- **Domain Shift & Demographics:** The Kaggle Pneumonia dataset is predominantly pediatric, and HAM10000 predominantly contains lighter skin tones. Performance can degrade on external clinical cohorts.
- **Cost of False Negatives:** Missing an urgent condition (e.g., pneumonia, TB, or melanoma) carries high clinical risk; therefore, triage thresholds are intentionally biased toward high sensitivity at the cost of extra `REVIEW` flags.
- **Heatmap Faithfulness:** Grad-CAM operates on a coarse `7x7` final feature map and can appear visually plausible even when unfaithful; heatmaps must be treated as decision-support aids rather than precise lesion segmentation.
- **Regulatory & Privacy:** No real patient data is used. Any clinical deployment would require prospective multi-center validation, bias auditing, and regulatory clearance (FDA/CE).

---

## 9. Conclusion
This project demonstrates a complete, reproducible, and explainable medical image triage pipeline across Chest X-Ray (Pneumonia & Tuberculosis) and Dermoscopy (7-Class Skin Lesions), combining transfer learning, leak-free evaluation, probability calibration, uncertainty abstention, and visual saliency explanations inside a unified Streamlit interface.
