# 🏥 Medical Image Triage with Explainability

> **Disclaimer:** This is an academic research and learning prototype only. It must **not** be used for clinical diagnosis, medical decision-making, or patient care. Use only public, de-identified datasets and respect their licenses.

An end-to-end deep learning triage and explainability system built with **PyTorch**, **DenseNet-121**, **Temperature Scaling**, **MC Dropout**, **Grad-CAM**, and **Streamlit**. Given a medical image, it predicts the likely condition, calibrates confidence, estimates uncertainty, assigns a triage priority (`URGENT`, `REVIEW`, or `ROUTINE`), and highlights clinically relevant regions with visual heatmaps.

---

## Supported Tasks

| Task | Modality | Classes | Dataset |
|---|---|---|---|
| **Pneumonia** (`pneumonia`) | Chest X-Ray | `NORMAL`, `PNEUMONIA` | Kaggle Chest X-Ray Pneumonia |
| **Tuberculosis** (`tb`) | Chest X-Ray | `NORMAL`, `TUBERCULOSIS` | TB Chest X-Ray Database (NIH/NLM) |
| **Skin Lesions** (`skin`) | Dermoscopy | `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc` | HAM10000 (7-Class) |
| **Brain Tumor** (`brain`) | Brain MRI | `glioma`, `meningioma`, `notumor`, `pituitary` | Brain Tumor MRI Dataset (Kaggle) |
| **Diabetic Retinopathy** (`dr`) | Retinal Fundus | `No_DR`, `Mild`, `Moderate`, `Severe`, `Proliferative_DR` | APTOS 2019 / Gaussian-Filtered DR |

---

## Key Capabilities

- **Transfer Learning:** Two-stage fine-tuning on pretrained `DenseNet-121` (with `ResNet-50` and `EfficientNet-B0` ablation support).
- **Leak-Free Splitting:** Patient-level (`patient_id`) splits for Chest X-Rays and lesion-level (`lesion_id`) splits for HAM10000 saved as reproducible CSVs.
- **Modality-Aware Augmentation:** Anatomically safe transforms for X-rays (no horizontal flips, optional CLAHE) and dermoscopy-specific transforms for skin lesions (flips, rotation, color jitter, optional hair removal).
- **Calibration & Uncertainty:** Post-hoc Temperature Scaling, Expected Calibration Error (ECE), reliability diagrams, and MC Dropout entropy-based abstention (`REVIEW`).
- **Explainability:** `Grad-CAM`, `Grad-CAM++`, and `Score-CAM` overlays plus automated galleries of correct, incorrect, and uncertain predictions.
- **4-Way Modality Routing:** `DenseNet-121` modality router (`src/modality_router.py`) with raw retinal aperture detection automatically routes Chest X-Ray, Brain MRI, Dermoscopy, and Retinal Fundus uploads.
- **Interactive Demo:** Unified Streamlit web app (`app.py`) supporting all five tasks with gradient probability cards and a benchmark evaluation tab.

---

## Project Structure

```text
├── app.py                  # Unified Streamlit web demo
├── requirements.txt        # Python dependencies
├── REPORT.md               # Methodology, evaluation plan, limitations & ethics
├── src/
│   ├── config.py           # Task registry, hyperparameters & triage thresholds
│   ├── data.py             # Leak-free splits, transforms & DataLoaders
│   ├── model.py            # DenseNet-121 / ResNet-50 / EfficientNet-B0 & losses
│   ├── train.py            # Two-stage training, calibration & threshold tuning
│   ├── calibration.py      # Temperature scaling, ECE & MC Dropout uncertainty
│   ├── triage.py           # URGENT / REVIEW / ROUTINE priority assignment
│   ├── explainability.py   # Grad-CAM, Grad-CAM++, Score-CAM & gallery builder
│   ├── modality_router.py  # 4-way auto-routing across X-Ray, Brain MRI, Skin & DR
│   └── evaluate.py         # AUROC, sensitivity, specificity, curves & reports
└── tests/
    └── test_pipeline.py    # Unit & end-to-end smoke tests
```

---

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train & evaluate a task (pneumonia, tb, skin, brain, or dr)
python -m src.train --task pneumonia
python -m src.evaluate --task pneumonia

# 3. (Optional) Train the 4-way modality auto-router
python -m src.modality_router

# 4. Launch the interactive web demo
python -m streamlit run app.py
```

For full methodology, evaluation details, and ethical considerations, see [REPORT.md](REPORT.md).
