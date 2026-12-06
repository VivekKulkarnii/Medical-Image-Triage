"""Streamlit web demo for Medical Image Triage with Explainability (Pneumonia, TB, Skin Lesions)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.calibration import predict_with_mc_dropout
from src.config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    DISCLAIMER_TEXT,
    OUTPUTS_DIR,
    SKIN_CLASS_NAMES,
    TASKS,
    TriageConfig,
    get_task_spec,
)
from src.data import (
    create_synthetic_dataset,
    create_synthetic_skin_dataset,
    create_synthetic_tb_dataset,
    get_transforms,
)
from src.explainability import compare_cam_methods, generate_cam_overlay
from src.model import build_model
from src.triage import classify_triage

st.set_page_config(
    page_title="Medical Image Triage with Explainability",
    page_icon="🏥",
    layout="wide",
)

st.error(f"⚠️ **{DISCLAIMER_TEXT}**")
st.title("🏥 Medical Image Triage with Explainability")
st.caption(
    "DenseNet-121 Transfer Learning • Temperature-Scaled Calibration • "
    "MC Dropout Uncertainty • Grad-CAM / Grad-CAM++ / Score-CAM"
)


@st.cache_resource
def load_inference_model(checkpoint_path_str: str, task_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_task_spec(task_name)
    ckpt_path = Path(checkpoint_path_str)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        backbone = ckpt.get("backbone", "densenet121")
        classes = ckpt.get("classes", spec.classes)
        urgent_classes = ckpt.get("urgent_classes", spec.urgent_classes)
        dropout_p = float(ckpt.get("dropout_p", 0.2))
        temperature = float(ckpt.get("temperature", 1.0))
        review_thr = float(ckpt.get("review_threshold", 0.35))
        urgent_thr = float(ckpt.get("urgent_threshold", 0.70))
        model = build_model(
            backbone=backbone,
            num_classes=len(classes),
            pretrained=False,
            dropout_p=dropout_p,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        loaded_from_ckpt = True
    else:
        backbone = "densenet121"
        classes = spec.classes
        urgent_classes = spec.urgent_classes
        temperature = 1.0
        review_thr = 0.35
        urgent_thr = 0.70
        model = build_model(
            backbone=backbone,
            num_classes=len(classes),
            pretrained=True,
            dropout_p=0.2,
        )
        loaded_from_ckpt = False

    model.to(device).eval()
    return (
        model,
        device,
        backbone,
        classes,
        urgent_classes,
        temperature,
        review_thr,
        urgent_thr,
        loaded_from_ckpt,
    )


# Sidebar controls
st.sidebar.header("Configuration")
task_display_map = {spec.display_name: key for key, spec in TASKS.items()}
selected_display = st.sidebar.selectbox("Clinical Task", list(task_display_map.keys()))
task_key = task_display_map[selected_display]
spec = get_task_spec(task_key)

default_ckpt_name = (
    "densenet121_best.pt" if task_key == "pneumonia" else f"{task_key}_densenet121_best.pt"
)
default_ckpt = CHECKPOINTS_DIR / default_ckpt_name
ckpt_input = st.sidebar.text_input("Checkpoint path", value=str(default_ckpt))

(
    model,
    device,
    backbone,
    classes,
    urgent_classes,
    temperature,
    default_rev_thr,
    default_urg_thr,
    loaded_from_ckpt,
) = load_inference_model(ckpt_input, task_key)

if not loaded_from_ckpt:
    st.sidebar.warning(
        f"No trained checkpoint found at `{ckpt_input}`. Running with ImageNet-pretrained "
        f"backbone & uncalibrated head for UI preview. Train with `python -m src.train --task {task_key}`."
    )
else:
    st.sidebar.success(f"Loaded `{backbone}` checkpoint for `{task_key}` (T={temperature:.2f})")

cam_choice = st.sidebar.selectbox(
    "Explainability Method",
    ["Grad-CAM", "Grad-CAM++", "Score-CAM", "Compare All 3"],
)
overlay_opacity = st.sidebar.slider("Heatmap Overlay Weight", 0.1, 0.9, 0.45, 0.05)

use_clahe = False
use_hair_removal = False
if spec.is_xray:
    use_clahe = st.sidebar.checkbox("Apply CLAHE preprocessing", value=False)
else:
    use_hair_removal = st.sidebar.checkbox("Apply Hair Removal preprocessing", value=False)

mc_passes = st.sidebar.slider("MC Dropout Passes", 5, 30, 15, 5)
max_entropy = float(np.log(len(classes)))
urgent_thr = st.sidebar.slider("Urgent Threshold", 0.40, 0.95, float(default_urg_thr), 0.05)
review_thr = st.sidebar.slider("Review Threshold", 0.10, 0.60, float(default_rev_thr), 0.05)
default_ent = min(0.55 if len(classes) == 2 else 1.40, max_entropy * 0.85)
entropy_thr = st.sidebar.slider(
    "Uncertainty Abstain Entropy",
    0.20,
    round(max_entropy, 2),
    round(default_ent, 2),
    0.05,
)

triage_cfg = TriageConfig(
    urgent_threshold=urgent_thr,
    review_threshold=review_thr,
    entropy_abstain_threshold=entropy_thr,
    mc_dropout_passes=mc_passes,
)

tab_triage, tab_eval = st.tabs(["🔍 Triage & Explainability", "📊 Evaluation & Gallery"])

with tab_triage:
    col_up, col_sample = st.columns([2, 1])
    with col_up:
        modality_label = "frontal Chest X-Ray" if spec.is_xray else "Skin Lesion (dermoscopy)"
        uploaded = st.file_uploader(
            f"Upload a {modality_label} image (JPG/PNG) — public de-identified images only",
            type=["jpg", "jpeg", "png"],
        )
    with col_sample:
        if task_key == "pneumonia":
            sample_opts = ["None", "Sample NORMAL", "Sample PNEUMONIA"]
        elif task_key == "tb":
            sample_opts = ["None", "Sample NORMAL", "Sample TUBERCULOSIS"]
        else:
            sample_opts = ["None", "Sample mel (Melanoma)", "Sample nv (Nevus)", "Sample vasc"]
        sample_choice = st.selectbox("Or try a synthetic sample", sample_opts)

    pil_img = None
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
    elif sample_choice != "None":
        sample_root = DATA_DIR / f"sample_{task_key}"
        if task_key == "pneumonia":
            if not (sample_root / "test").exists():
                create_synthetic_dataset(sample_root)
            cls_folder = "NORMAL" if "NORMAL" in sample_choice else "PNEUMONIA"
            sample_files = sorted((sample_root / "test" / cls_folder).glob("*.jpeg"))
        elif task_key == "tb":
            if not sample_root.exists():
                create_synthetic_tb_dataset(sample_root)
            cls_folder = "NORMAL" if "NORMAL" in sample_choice else "TUBERCULOSIS"
            sample_files = sorted((sample_root / cls_folder).glob("*.png"))
        else:
            if not (sample_root / "HAM10000_metadata.csv").exists():
                create_synthetic_skin_dataset(sample_root)
            meta = pd.read_csv(sample_root / "HAM10000_metadata.csv")
            target_dx = sample_choice.split()[1]
            row = meta[meta["dx"] == target_dx].iloc[0]
            sample_files = [sample_root / "HAM10000_images_part_1" / f"{row['image_id']}.jpg"]

        if sample_files:
            pil_img = Image.open(sample_files[0]).convert("RGB")

    if pil_img is not None:
        _, eval_tf = get_transforms(
            task=task_key,
            use_clahe=use_clahe,
            use_hair_removal=use_hair_removal,
        )
        input_tensor = eval_tf(pil_img).unsqueeze(0).to(device)

        with st.spinner("Running calibrated inference & MC Dropout uncertainty..."):
            mc_out = predict_with_mc_dropout(
                model,
                input_tensor,
                temperature=temperature,
                n_passes=mc_passes,
            )

        probs = mc_out["probs_mean"][0]
        entropy = float(mc_out["entropy"][0])
        pred_idx = int(np.argmax(probs))
        std_pred = float(mc_out["probs_std"][0, pred_idx])
        triage_res = classify_triage(
            probs,
            entropy,
            std_pred,
            cfg=triage_cfg,
            classes=classes,
            urgent_classes=urgent_classes,
        )

        # Triage banner
        if triage_res.priority == "URGENT":
            st.error(f"### 🚨 Triage Priority: URGENT\n{triage_res.reason}")
        elif triage_res.priority == "REVIEW":
            st.warning(f"### ⚠️ Triage Priority: REVIEW\n{triage_res.reason}")
        else:
            st.success(f"### ✅ Triage Priority: ROUTINE\n{triage_res.reason}")

        pred_display = SKIN_CLASS_NAMES.get(
            triage_res.predicted_class, triage_res.predicted_class
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Class", pred_display)
        c2.metric("Urgent-Class Risk", f"{triage_res.urgent_prob:.1%}")
        c3.metric("Uncertainty (Entropy)", f"{triage_res.entropy:.3f} nats")
        c4.metric("Abstain / Needs Review", "YES" if triage_res.abstained else "NO")

        st.subheader("Calibrated Class Probabilities")
        prob_df = pd.DataFrame(
            {
                "Class": [SKIN_CLASS_NAMES.get(c, c) for c in classes],
                "Probability": [float(probs[i]) for i in range(len(classes))],
            }
        ).set_index("Class")
        st.bar_chart(prob_df)

        st.subheader("Visual Explainability")
        image_weight = 1.0 - overlay_opacity

        if cam_choice == "Compare All 3":
            with st.spinner("Computing Grad-CAM, Grad-CAM++, and Score-CAM..."):
                overlays = compare_cam_methods(
                    model, input_tensor, target_class=pred_idx, backbone=backbone
                )
            cols = st.columns(4)
            cols[0].image(pil_img.resize((224, 224)), caption="Input Image", use_container_width=True)
            cols[1].image(overlays["gradcam"], caption="Grad-CAM", use_container_width=True)
            cols[2].image(overlays["gradcam++"], caption="Grad-CAM++", use_container_width=True)
            cols[3].image(overlays["scorecam"], caption="Score-CAM", use_container_width=True)
        else:
            method_key = cam_choice.lower().replace("-", "")
            with st.spinner(f"Computing {cam_choice}..."):
                _, overlay = generate_cam_overlay(
                    model,
                    input_tensor,
                    target_class=pred_idx,
                    method=method_key,
                    backbone=backbone,
                    image_weight=image_weight,
                )
            c_left, c_right = st.columns(2)
            c_left.image(pil_img.resize((224, 224)), caption="Input Image", use_container_width=True)
            c_right.image(
                overlay,
                caption=f"{cam_choice} Overlay (target: {classes[pred_idx]})",
                use_container_width=True,
            )

        st.info(f"ℹ️ {DISCLAIMER_TEXT}")
    else:
        st.info("Upload an image or select a synthetic sample above to run triage.")

with tab_eval:
    task_out_dir = OUTPUTS_DIR if task_key == "pneumonia" else (OUTPUTS_DIR / task_key)
    summary_path = task_out_dir / "evaluation_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        test_m = summary["test"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test AUROC", f"{test_m['auroc']:.4f}")
        m2.metric("Sensitivity (Recall)", f"{test_m.get('sensitivity', test_m.get('sensitivity_pneumonia', 0)):.4f}")
        m3.metric("Specificity", f"{test_m.get('specificity', test_m.get('specificity_normal', 0)):.4f}")
        m4.metric("ECE (After Temp. Scaling)", f"{test_m['ece_after']:.4f}")

        if "melanoma_recall" in test_m:
            st.metric("Melanoma (mel) Recall", f"{test_m['melanoma_recall']:.4f}")

        img_cols = st.columns(2)
        for idx, (fname, title) in enumerate(
            [
                ("roc_pr_curves.png", "ROC & Precision-Recall Curves"),
                ("confusion_matrix.png", "Confusion Matrix"),
                ("reliability_diagram.png", "Calibration Reliability Diagram"),
                ("gradcam_gallery.png", "Grad-CAM Gallery"),
            ]
        ):
            p = task_out_dir / fname
            if p.exists():
                img_cols[idx % 2].image(str(p), caption=title, use_container_width=True)
    else:
        st.info(
            f"No evaluation outputs found for `{task_key}` yet. "
            f"Run `python -m src.evaluate --task {task_key}` to generate them."
        )
