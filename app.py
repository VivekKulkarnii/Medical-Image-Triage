"""Streamlit web demo for Medical Image Triage with Auto-Detection (Pneumonia, TB, Skin Lesions)."""

import json
from pathlib import Path
from typing import Dict, Tuple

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
    SPLITS_DIR,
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
    page_title="MedTriage AI • Auto-Detect Medical Triage",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 0.9rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    .disclaimer-bar {
        background: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #f59e0b;
        padding: 0.65rem 1rem;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-bottom: 1.1rem;
    }
    .triage-card {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid transparent;
    }
    .triage-urgent {
        background: rgba(239, 68, 68, 0.12);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .triage-review {
        background: rgba(245, 158, 11, 0.12);
        border-color: rgba(245, 158, 11, 0.45);
    }
    .triage-routine {
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .triage-badge {
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🏥 MedTriage AI — Automatic Medical Image Triage</div>
        <p class="hero-sub">
            Automatic Modality Routing (Chest X-Ray vs. Dermoscopy) &nbsp;•&nbsp;
            Pneumonia, Tuberculosis &amp; 7-Class Skin Lesions &nbsp;•&nbsp;
            Calibrated Uncertainty &amp; Grad-CAM
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="disclaimer-bar">⚠️ <strong>{DISCLAIMER_TEXT}</strong></div>',
    unsafe_allow_html=True,
)


def detect_modality(pil_img: Image.Image) -> Tuple[str, float]:
    """Detect whether an uploaded image is a grayscale Chest X-Ray or color Skin Dermoscopy.

    Returns:
        ('chest_xray' | 'dermoscopy', mean_chroma)
    """
    rgb = np.asarray(pil_img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    chroma = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
    modality = "chest_xray" if chroma < 0.04 else "dermoscopy"
    return modality, chroma


@st.cache_resource
def load_all_models() -> Tuple[Dict[str, Dict], torch.device]:
    """Load trained checkpoints for Pneumonia, Tuberculosis, and Skin Lesions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_files = {
        "pneumonia": CHECKPOINTS_DIR / "densenet121_best.pt",
        "tb": CHECKPOINTS_DIR / "tb_densenet121_best.pt",
        "skin": CHECKPOINTS_DIR / "skin_densenet121_best.pt",
    }

    loaded: Dict[str, Dict] = {}
    for task_key, ckpt_path in ckpt_files.items():
        spec = get_task_spec(task_key)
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
            from_ckpt = True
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
            from_ckpt = False

        model.to(device).eval()
        loaded[task_key] = {
            "model": model,
            "backbone": backbone,
            "classes": classes,
            "urgent_classes": urgent_classes,
            "temperature": temperature,
            "review_thr": review_thr,
            "urgent_thr": urgent_thr,
            "from_ckpt": from_ckpt,
        }
    return loaded, device


models_dict, device = load_all_models()

# Sidebar controls (no manual disease selection required)
st.sidebar.header("⚙️ System Status")
for t_key, info in models_dict.items():
    label = TASKS[t_key].display_name
    if info["from_ckpt"]:
        st.sidebar.success(f"✓ {label} (T={info['temperature']:.2f})")
    else:
        st.sidebar.warning(f"⚠ {label} (untrained preview)")

st.sidebar.divider()
st.sidebar.subheader("🔥 Explainability")
cam_choice = st.sidebar.selectbox(
    "CAM Method",
    ["Grad-CAM", "Grad-CAM++", "Score-CAM", "Compare All 3"],
)
overlay_opacity = st.sidebar.slider("Heatmap Opacity", 0.1, 0.9, 0.45, 0.05)
use_clahe = st.sidebar.checkbox("Apply CLAHE (for X-Rays)", value=False)
use_hair_removal = st.sidebar.checkbox("Apply Hair Removal (for Skin)", value=False)

st.sidebar.divider()
st.sidebar.subheader("🎯 Uncertainty & MC Dropout")
mc_passes = st.sidebar.slider("MC Dropout Passes", 5, 30, 15, 5)

tab_triage, tab_eval = st.tabs(["🔍 Auto-Detect Triage", "📊 Evaluation & Gallery"])

with tab_triage:
    col_up, col_sample = st.columns([2.0, 1.2])
    with col_up:
        uploaded = st.file_uploader(
            "Upload ANY medical image (Chest X-Ray or Skin Lesion JPG/PNG) — disease is detected automatically",
            type=["jpg", "jpeg", "png"],
        )

    with col_sample:
        sample_opts = [
            "None",
            "Test X-Ray: NORMAL",
            "Test X-Ray: PNEUMONIA",
            "Test X-Ray: TUBERCULOSIS",
            "Test Skin: mel (Melanoma)",
            "Test Skin: bcc (Basal cell carcinoma)",
            "Test Skin: nv (Nevus)",
            "Synthetic: PNEUMONIA",
            "Synthetic: TUBERCULOSIS",
            "Synthetic: Melanoma",
        ]
        sample_choice = st.selectbox("Or pick a sample image", sample_opts)
        sample_idx = (
            st.number_input("Sample index", min_value=0, max_value=500, value=0, step=1)
            if sample_choice.startswith("Test ")
            else 0
        )

    pil_img = None
    ground_truth_label = None
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
    elif sample_choice != "None":
        if sample_choice.startswith("Test X-Ray:"):
            cls_name = sample_choice.split(":")[1].strip()
            t_key = "tb" if cls_name == "TUBERCULOSIS" else "pneumonia"
            csv_p = (SPLITS_DIR / "test.csv") if t_key == "pneumonia" else (SPLITS_DIR / "tb" / "test.csv")
            if csv_p.exists():
                sub = pd.read_csv(csv_p)
                sub = sub[sub["label"] == cls_name]
                if not sub.empty:
                    row = sub.iloc[int(sample_idx) % len(sub)]
                    if Path(row["path"]).exists():
                        pil_img = Image.open(row["path"]).convert("RGB")
                        ground_truth_label = cls_name
        elif sample_choice.startswith("Test Skin:"):
            cls_name = sample_choice.split(":")[1].strip().split()[0]
            csv_p = SPLITS_DIR / "skin" / "test.csv"
            if csv_p.exists():
                sub = pd.read_csv(csv_p)
                sub = sub[sub["label"] == cls_name]
                if not sub.empty:
                    row = sub.iloc[int(sample_idx) % len(sub)]
                    if Path(row["path"]).exists():
                        pil_img = Image.open(row["path"]).convert("RGB")
                        ground_truth_label = SKIN_CLASS_NAMES.get(cls_name, cls_name)
        elif sample_choice == "Synthetic: PNEUMONIA":
            s_root = DATA_DIR / "sample_pneumonia"
            if not (s_root / "test").exists():
                create_synthetic_dataset(s_root)
            f_list = sorted((s_root / "test" / "PNEUMONIA").glob("*.jpeg"))
            if f_list:
                pil_img = Image.open(f_list[0]).convert("RGB")
                ground_truth_label = "PNEUMONIA (Synthetic)"
        elif sample_choice == "Synthetic: TUBERCULOSIS":
            s_root = DATA_DIR / "sample_tb"
            if not s_root.exists():
                create_synthetic_tb_dataset(s_root)
            f_list = sorted((s_root / "TUBERCULOSIS").glob("*.png"))
            if f_list:
                pil_img = Image.open(f_list[0]).convert("RGB")
                ground_truth_label = "TUBERCULOSIS (Synthetic)"
        elif sample_choice == "Synthetic: Melanoma":
            s_root = DATA_DIR / "sample_skin"
            if not (s_root / "HAM10000_metadata.csv").exists():
                create_synthetic_skin_dataset(s_root)
            meta = pd.read_csv(s_root / "HAM10000_metadata.csv")
            row = meta[meta["dx"] == "mel"].iloc[0]
            pil_img = Image.open(s_root / "HAM10000_images_part_1" / f"{row['image_id']}.jpg").convert("RGB")
            ground_truth_label = "Melanoma (Synthetic)"

    if pil_img is not None:
        modality, chroma = detect_modality(pil_img)

        if modality == "chest_xray":
            st.info(
                f"🔎 **Auto-Detected Modality:** Chest X-Ray (chroma={chroma:.3f}) — "
                "Screening simultaneously for **Pneumonia** and **Tuberculosis (TB)**."
            )
            _, eval_tf = get_transforms(task="pneumonia", use_clahe=use_clahe)
            input_tensor = eval_tf(pil_img).unsqueeze(0).to(device)

            xray_results = {}
            with st.spinner("Screening Chest X-Ray for Pneumonia & Tuberculosis..."):
                for t_key in ("pneumonia", "tb"):
                    m_info = models_dict[t_key]
                    mc_out = predict_with_mc_dropout(
                        m_info["model"],
                        input_tensor,
                        temperature=m_info["temperature"],
                        n_passes=mc_passes,
                    )
                    probs = mc_out["probs_mean"][0]
                    entropy = float(mc_out["entropy"][0])
                    std_pos = float(mc_out["probs_std"][0, 1])
                    cfg = TriageConfig(
                        urgent_threshold=m_info["urgent_thr"],
                        review_threshold=m_info["review_thr"],
                        entropy_abstain_threshold=0.55,
                        mc_dropout_passes=mc_passes,
                    )
                    t_res = classify_triage(
                        probs,
                        entropy,
                        std_pos,
                        cfg=cfg,
                        classes=m_info["classes"],
                        urgent_classes=m_info["urgent_classes"],
                    )
                    xray_results[t_key] = {
                        "probs": probs,
                        "entropy": entropy,
                        "triage": t_res,
                        "info": m_info,
                    }

            pneu_prob = xray_results["pneumonia"]["triage"].urgent_prob
            tb_prob = xray_results["tb"]["triage"].urgent_prob
            primary_task = "tb" if tb_prob > pneu_prob else "pneumonia"
            primary = xray_results[primary_task]
            primary_triage = primary["triage"]
            primary_info = primary["info"]

            # Overall Chest X-Ray finding
            if pneu_prob < xray_results["pneumonia"]["info"]["review_thr"] and tb_prob < xray_results["tb"]["info"]["review_thr"]:
                overall_finding = "NORMAL (No Pneumonia / TB detected)"
            elif primary_task == "tb":
                overall_finding = "TUBERCULOSIS"
            else:
                overall_finding = "PNEUMONIA"

            tier_style = {
                "URGENT": ("triage-urgent", f"🚨 Triage Priority: URGENT — {overall_finding}"),
                "REVIEW": ("triage-review", f"⚠️ Triage Priority: REVIEW — {overall_finding}"),
                "ROUTINE": ("triage-routine", f"✅ Triage Priority: ROUTINE — {overall_finding}"),
            }[primary_triage.priority]
            st.markdown(
                f"""
                <div class="triage-card {tier_style[0]}">
                    <div class="triage-badge">{tier_style[1]}</div>
                    <div>{primary_triage.reason}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if ground_truth_label is not None:
                st.caption(f"Ground-Truth Label (from sample/test set): **{ground_truth_label}**")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Detected Condition", overall_finding)
            c2.metric("Pneumonia Risk", f"{pneu_prob:.1%}")
            c3.metric("Tuberculosis Risk", f"{tb_prob:.1%}")
            c4.metric("Uncertainty (Entropy)", f"{primary['entropy']:.3f} nats")

            # Use primary finding's model for Grad-CAM
            cam_model = primary_info["model"]
            cam_backbone = primary_info["backbone"]
            cam_target_idx = int(np.argmax(primary["probs"]))
            cam_target_name = primary_info["classes"][cam_target_idx]

            prob_df = pd.DataFrame(
                {
                    "Condition": ["NORMAL (Avg)", "PNEUMONIA", "TUBERCULOSIS"],
                    "Probability": [
                        float(1.0 - max(pneu_prob, tb_prob)),
                        float(pneu_prob),
                        float(tb_prob),
                    ],
                }
            ).sort_values("Probability", ascending=False)

        else:
            st.info(
                f"🔎 **Auto-Detected Modality:** Skin Lesion / Dermoscopy (chroma={chroma:.3f}) — "
                "Running **7-Class Skin Lesion Classifier (HAM10000)**."
            )
            _, eval_tf = get_transforms(task="skin", use_hair_removal=use_hair_removal)
            input_tensor = eval_tf(pil_img).unsqueeze(0).to(device)

            m_info = models_dict["skin"]
            with st.spinner("Classifying 7-class Skin Lesion..."):
                mc_out = predict_with_mc_dropout(
                    m_info["model"],
                    input_tensor,
                    temperature=m_info["temperature"],
                    n_passes=mc_passes,
                )
            probs = mc_out["probs_mean"][0]
            entropy = float(mc_out["entropy"][0])
            pred_idx = int(np.argmax(probs))
            std_pred = float(mc_out["probs_std"][0, pred_idx])
            cfg = TriageConfig(
                urgent_threshold=m_info["urgent_thr"],
                review_threshold=m_info["review_thr"],
                entropy_abstain_threshold=1.40,
                mc_dropout_passes=mc_passes,
            )
            t_res = classify_triage(
                probs,
                entropy,
                std_pred,
                cfg=cfg,
                classes=m_info["classes"],
                urgent_classes=m_info["urgent_classes"],
            )
            pred_display = SKIN_CLASS_NAMES.get(t_res.predicted_class, t_res.predicted_class)

            tier_style = {
                "URGENT": ("triage-urgent", f"🚨 Triage Priority: URGENT — {pred_display}"),
                "REVIEW": ("triage-review", f"⚠️ Triage Priority: REVIEW — {pred_display}"),
                "ROUTINE": ("triage-routine", f"✅ Triage Priority: ROUTINE — {pred_display}"),
            }[t_res.priority]
            st.markdown(
                f"""
                <div class="triage-card {tier_style[0]}">
                    <div class="triage-badge">{tier_style[1]}</div>
                    <div>{t_res.reason}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if ground_truth_label is not None:
                st.caption(f"Ground-Truth Label (from sample/test set): **{ground_truth_label}**")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Detected Lesion", pred_display)
            c2.metric("Malignant Risk (mel/bcc/akiec)", f"{t_res.urgent_prob:.1%}")
            c3.metric("Uncertainty (Entropy)", f"{t_res.entropy:.3f} nats")
            c4.metric("Abstain / Needs Review", "YES" if t_res.abstained else "NO")

            cam_model = m_info["model"]
            cam_backbone = m_info["backbone"]
            cam_target_idx = pred_idx
            cam_target_name = m_info["classes"][pred_idx]

            prob_df = pd.DataFrame(
                {
                    "Condition": [SKIN_CLASS_NAMES.get(c, c) for c in m_info["classes"]],
                    "Probability": [float(probs[i]) for i in range(len(m_info["classes"]))],
                }
            ).sort_values("Probability", ascending=False)

        # Shared Explainability + Probability display
        left_col, right_col = st.columns([1.35, 1.0])
        with left_col:
            st.subheader("Visual Explainability")
            image_weight = 1.0 - overlay_opacity
            if cam_choice == "Compare All 3":
                with st.spinner("Computing Grad-CAM, Grad-CAM++, and Score-CAM..."):
                    overlays = compare_cam_methods(
                        cam_model,
                        input_tensor,
                        target_class=cam_target_idx,
                        backbone=cam_backbone,
                    )
                cols = st.columns(4)
                cols[0].image(pil_img.resize((224, 224)), caption="Input", use_container_width=True)
                cols[1].image(overlays["gradcam"], caption="Grad-CAM", use_container_width=True)
                cols[2].image(overlays["gradcam++"], caption="Grad-CAM++", use_container_width=True)
                cols[3].image(overlays["scorecam"], caption="Score-CAM", use_container_width=True)
            else:
                method_key = cam_choice.lower().replace("-", "")
                with st.spinner(f"Computing {cam_choice}..."):
                    _, overlay = generate_cam_overlay(
                        cam_model,
                        input_tensor,
                        target_class=cam_target_idx,
                        method=method_key,
                        backbone=cam_backbone,
                        image_weight=image_weight,
                    )
                c_in, c_cam = st.columns(2)
                c_in.image(pil_img.resize((224, 224)), caption="Input Image", use_container_width=True)
                c_cam.image(
                    overlay,
                    caption=f"{cam_choice} (target: {cam_target_name})",
                    use_container_width=True,
                )

        with right_col:
            st.subheader("Calibrated Probabilities")
            st.bar_chart(prob_df.set_index("Condition"))
            prob_disp = prob_df.copy()
            prob_disp["Probability"] = prob_disp["Probability"].map(lambda v: f"{v:.2%}")
            st.dataframe(prob_disp, use_container_width=True, hide_index=True)

        st.caption(f"ℹ️ {DISCLAIMER_TEXT}")
    else:
        st.info(
            "👆 Upload any **Chest X-Ray** or **Skin Lesion** image (or pick a sample) — "
            "the system automatically detects the modality and predicts the condition."
        )

with tab_eval:
    overview_rows = []
    for t_key, t_spec in TASKS.items():
        t_out = OUTPUTS_DIR if t_key == "pneumonia" else (OUTPUTS_DIR / t_key)
        t_sum = t_out / "evaluation_summary.json"
        if t_sum.exists():
            with open(t_sum, "r", encoding="utf-8") as f:
                s_data = json.load(f)["test"]
            overview_rows.append(
                {
                    "Task": t_spec.display_name,
                    "Test Samples": s_data.get("n_samples", "-"),
                    "AUROC": f"{s_data['auroc']:.4f}",
                    "Sensitivity": f"{s_data.get('sensitivity', s_data.get('sensitivity_pneumonia', 0)):.2%}",
                    "Specificity": f"{s_data.get('specificity', s_data.get('specificity_normal', 0)):.2%}",
                    "Accuracy": f"{s_data.get('accuracy', 0):.2%}",
                    "ECE (Calibrated)": f"{s_data['ece_after']:.4f}",
                }
            )
    if overview_rows:
        st.subheader("All Trained Models — Test Set Benchmark")
        st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)
        st.divider()

    eval_task_display = st.selectbox(
        "Inspect Detailed Evaluation Charts For",
        [spec.display_name for spec in TASKS.values()],
    )
    eval_task_key = next(k for k, v in TASKS.items() if v.display_name == eval_task_display)
    task_out_dir = OUTPUTS_DIR if eval_task_key == "pneumonia" else (OUTPUTS_DIR / eval_task_key)
    summary_path = task_out_dir / "evaluation_summary.json"

    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        test_m = summary["test"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test AUROC", f"{test_m['auroc']:.4f}")
        m2.metric(
            "Sensitivity (Recall)",
            f"{test_m.get('sensitivity', test_m.get('sensitivity_pneumonia', 0)):.4f}",
        )
        m3.metric(
            "Specificity",
            f"{test_m.get('specificity', test_m.get('specificity_normal', 0)):.4f}",
        )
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

        if "classification_report" in test_m:
            with st.expander("📋 Per-Class Classification Report"):
                rep_df = pd.DataFrame(test_m["classification_report"]).T
                st.dataframe(rep_df.round(4), use_container_width=True)
    else:
        st.info(
            f"No evaluation outputs found for `{eval_task_key}` yet. "
            f"Run `python -m src.evaluate --task {eval_task_key}` to generate them."
        )
