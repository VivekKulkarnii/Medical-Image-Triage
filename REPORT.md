# Project Report: Medical Image Triage with Explainability

> **Safety Disclaimer:** This system is an academic research and learning prototype only. It is not a medical device and must not be used for clinical diagnosis or patient care.

## 1. Problem Statement & Objectives
Radiology services often face large backlogs where urgent cases wait in the same queue as routine ones. This project builds an automated Chest X-Ray triage prototype that:
1. Classifies frontal chest X-rays into `NORMAL` vs `PNEUMONIA` using a fine-tuned `DenseNet-121`.
2. Ranks cases into `URGENT`, `REVIEW`, or `ROUTINE` priorities using calibrated probabilities and MC Dropout uncertainty.
3. Provides visual explanations (`Grad-CAM`, `Grad-CAM++`, `Score-CAM`) so reviewers can verify whether predictions rely on clinically relevant lung regions rather than image artifacts.

## 2. Method
- **Data Preparation (`src/data.py`):**
  - Official Kaggle `train/` and `val/` folders are merged (as `val/` has only 16 images) and split at the **patient level** using `GroupShuffleSplit` (`random_state=42`, `val_size=0.15`) so no patient appears in both train and validation splits.
  - Split CSVs are saved under `splits/` for full reproducibility.
  - Images are converted to 3-channel grayscale, resized to `224x224`, and normalized with ImageNet mean/std identically at train and test time.
  - Augmentations include small rotation (`±10°`), random crop, brightness/contrast jitter, and optional CLAHE. Horizontal flips are explicitly excluded as they reverse thoracic anatomy.
- **Imbalance Handling (`src/model.py`):**
  - The dataset has an approximate 3:1 Pneumonia-to-Normal ratio; inverse-frequency class weights are used in `CrossEntropyLoss` (with optional `FocalLoss`).
- **Two-Stage Training (`src/train.py`):**
  - **Stage 1:** Freeze `DenseNet-121` features and train the dropout + linear classifier head (`lr=1e-3`).
  - **Stage 2:** Unfreeze all layers and fine-tune with `AdamW` (`lr=1e-4`), cosine annealing (or `ReduceLROnPlateau`), mixed precision, and early stopping, checkpointing by **best validation AUROC**.
- **Calibration & Uncertainty (`src/calibration.py`):**
  - Post-hoc **Temperature Scaling** is fit on validation logits.
  - **MC Dropout** (15 stochastic forward passes) estimates predictive entropy; high-entropy predictions abstain and route to `REVIEW`.
- **Triage Logic (`src/triage.py`):**
  - Validation-tuned thresholds prioritize high sensitivity for `PNEUMONIA` (`URGENT` ≥ `urgent_threshold`, `REVIEW` ≥ `review_threshold` or high entropy, else `ROUTINE`).

## 3. Evaluation Plan (`src/evaluate.py`)
- Primary metric: **AUROC**, alongside sensitivity (pneumonia recall), specificity (normal recall), precision, and F1.
- Visualizations generated in `outputs/`: `confusion_matrix.png`, `roc_pr_curves.png`, `reliability_diagram.png` (before vs. after temperature scaling), and `gradcam_gallery.png` (correct, incorrect, and uncertain cases).
- Supports external dataset evaluation (`--external-dir`) to measure domain-shift AUROC drop, and backbone ablations (`densenet121`, `resnet50`, `efficientnet_b0`).

## 4. Limitations, Risks & Ethics
- **Shortcut Learning:** Models may latch onto hospital text markers, borders, or scanner differences rather than lung pathology; Grad-CAM inspection is essential to catch these failures.
- **Domain Shift:** Performance degrades across hospitals, age groups (Kaggle dataset is primarily pediatric), and imaging protocols; external validation is required before any real-world claims.
- **Cost of False Negatives:** Missing a pneumonia case delays treatment, so triage thresholds are intentionally biased toward high sensitivity at the expense of more `REVIEW` flags.
- **Heatmap Faithfulness:** Saliency maps (Grad-CAM) highlight coarse spatial regions (`7x7` feature map) and can appear plausible even when unfaithful; they should be treated as decision-support aids, not ground-truth localization.
- **Privacy & Regulation:** Only public, de-identified datasets are used. Clinical deployment would require prospective multi-center clinical trials and regulatory approval (e.g., FDA/CE).
