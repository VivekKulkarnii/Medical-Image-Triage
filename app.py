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
    BRAIN_CLASS_NAMES,
    CHECKPOINTS_DIR,
    DATA_DIR,
    DISCLAIMER_TEXT,
    DR_CLASS_NAMES,
    OUTPUTS_DIR,
    SKIN_CLASS_NAMES,
    SPLITS_DIR,
    TASKS,
    TriageConfig,
    get_task_spec,
)
from src.data import (
    create_synthetic_brain_dataset,
    create_synthetic_dataset,
    create_synthetic_dr_dataset,
    create_synthetic_skin_dataset,
    create_synthetic_tb_dataset,
    get_transforms,
)
from src.explainability import compare_cam_methods, generate_cam_overlay
from src.modality_router import load_modality_router, predict_modality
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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
        --ink: #eaf3f5;
        --muted: #8ca4aa;
        --line: rgba(143, 184, 190, .14);
        --panel: #101b20;
        --teal: #5de0c2;
        --cyan: #7dd3fc;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        color: var(--ink);
        background: radial-gradient(ellipse at 72% -12%, rgba(20, 111, 119, .19), transparent 42%),
                    radial-gradient(ellipse at 0% 45%, rgba(16, 75, 82, .13), transparent 38%), #081115;
    }
    header[data-testid="stHeader"] {
        background: #081115;
        height: 2.75rem;
    }
    .block-container {
        max-width: 1500px;
        padding: 3.75rem 3rem 3rem !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d191d, #10191d 65%, #0c1519);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-family: 'Manrope', sans-serif; letter-spacing: -.025em;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: rgba(27, 153, 124, .12); border: 1px solid rgba(93, 224, 194, .23);
        border-radius: 13px;
    }
    h1, h2, h3, h4 { font-family: 'Manrope', sans-serif; letter-spacing: -.035em; }
    h2 { font-size: 1.45rem !important; }
    h3 { font-size: 1.12rem !important; }
    [data-testid="stTabs"] [role="tablist"] {
        gap: .55rem; border-bottom: 1px solid var(--line); padding-bottom: .25rem;
    }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0; padding: .65rem 1rem; color: #99b0b5;
        font-weight: 600; transition: all .18s ease;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--teal); background: rgba(45, 183, 158, .08);
        border-bottom: 2px solid var(--teal);
    }
    [data-testid="stFileUploader"] section {
        min-height: 132px; border: 1px dashed rgba(93, 224, 194, .4);
        border-radius: 16px; background: linear-gradient(135deg, rgba(22, 56, 58, .42), rgba(13, 27, 32, .78));
        transition: border .2s ease, background .2s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--teal); background: rgba(22, 70, 67, .35);
    }
    [data-testid="stFileUploader"] small { color: var(--muted) !important; }
    [data-testid="stSelectbox"] > div > div, [data-testid="stNumberInput"] > div > div {
        background: #111e23; border-color: var(--line); border-radius: 11px;
    }
    [data-testid="stMetric"] {
        min-height: 106px; background: linear-gradient(145deg, rgba(22, 40, 45, .88), rgba(14, 25, 30, .92));
        border: 1px solid var(--line); padding: 1rem 1.1rem; border-radius: 15px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, .14);
    }
    [data-testid="stMetricLabel"] { color: #9bb1b6 !important; font-size: .78rem; }
    [data-testid="stMetricValue"] { font-family: 'Manrope', sans-serif; font-size: 1.25rem; }
    [data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--line); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
    .eyebrow {
        color: var(--teal); font-size: .72rem; font-weight: 700; letter-spacing: .16em;
        text-transform: uppercase; margin-bottom: .6rem;
    }
    .hero-card {
        position: relative; overflow: hidden;
        background: radial-gradient(circle at 85% 5%, rgba(65, 204, 183, .19), transparent 32%),
                    linear-gradient(125deg, #101d23 0%, #11292e 57%, #12363a 100%);
        color: #f8fafc;
        padding: 1.8rem 2rem 1.65rem; border-radius: 21px;
        margin-bottom: 1rem; border: 1px solid rgba(93, 224, 194, .22);
        box-shadow: 0 18px 45px rgba(0, 0, 0, .2);
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-family: 'Manrope', sans-serif; font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
        background: linear-gradient(90deg, #f0f8f7 0%, #9de5e4 55%, #65e3c4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .status-pill {
        background: rgba(16, 185, 129, 0.12);
        color: #77e5c6;
        border: 1px solid rgba(93, 224, 194, 0.32);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #b3c9cc;
        margin: 0 0 0.75rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .mod-pill {
        background: rgba(225, 246, 245, 0.07);
        border: 1px solid rgba(190, 231, 228, 0.17);
        color: #d8e8e7;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .disclaimer-bar {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, .19); border-left: 4px solid #e9ae52;
        padding: 0.58rem 1rem;
        border-radius: 10px;
        font-size: 0.84rem;
        margin-bottom: 1.15rem;
    }
    .triage-card {
        padding: 1.05rem 1.25rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid transparent;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.16);
    }
    .triage-urgent {
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(239, 68, 68, 0.05));
        border-color: rgba(239, 68, 68, 0.5);
    }
    .triage-review {
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.16), rgba(245, 158, 11, 0.05));
        border-color: rgba(245, 158, 11, 0.5);
    }
    .triage-routine {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(16, 185, 129, 0.05));
        border-color: rgba(16, 185, 129, 0.5);
    }
    .triage-badge {
        font-size: 1.18rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 0.8rem 0.95rem;
        border-radius: 12px;
    }
    .prob-card {
        background: linear-gradient(145deg, rgba(20, 38, 43, .92), rgba(13, 24, 29, .96));
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    .prob-row {
        margin-bottom: 0.72rem;
    }
    .prob-row:last-child {
        margin-bottom: 0;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.86rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .prob-track {
        width: 100%;
        height: 9px;
        background: rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #38bdf8, #14b8a6);
    }
    .prob-fill-top {
        background: linear-gradient(90deg, #f97316, #ef4444);
    }
    .mod-card {
        background: linear-gradient(145deg, rgba(20, 38, 43, .82), rgba(13, 24, 29, .88));
        border: 1px solid var(--line); border-radius: 16px;
        padding: 1.15rem 1.1rem;
        height: 100%;
        transition: transform .2s ease, border-color .2s ease, background .2s ease;
    }
    .mod-card:hover { transform: translateY(-3px); border-color: rgba(93, 224, 194, .36); }
    .mod-icon {
        display: inline-flex; width: 34px; height: 34px; align-items: center; justify-content: center;
        border-radius: 10px; background: rgba(93, 224, 194, .1); margin-right: .55rem;
    }
    .mod-card-title {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .mod-card-desc {
        font-size: 0.83rem;
        color: #9db2b6;
        margin: 0;
    }
    @media (max-width: 900px) {
        .block-container { padding: 3.5rem 1.15rem 2rem !important; }
        .hero-card { padding: 1.35rem; }
        .hero-title { font-size: 1.4rem; }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-card">
        <div class="eyebrow">Imaging intelligence · research workspace</div>
        <div class="hero-top">
            <div class="hero-title">🏥 MedTriage AI — Intelligent Medical Triage</div>
            <span class="status-pill">● 4-Way Auto-Router • 5 Models Loaded</span>
        </div>
        <p class="hero-sub">
            Upload any scan for automatic modality routing, calibrated confidence, uncertainty-aware abstention, and Grad-CAM explainability.
        </p>
        <div class="pill-row">
            <span class="mod-pill">🫁 Chest X-Ray (Pneumonia &amp; TB)</span>
            <span class="mod-pill">🧠 Brain Tumor MRI (4-Class)</span>
            <span class="mod-pill">🔬 Skin Lesions (HAM10000 7-Class)</span>
            <span class="mod-pill">👁️ Retinal Fundus (DR 5-Grade)</span>
        </div>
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
    """Load trained checkpoints for Pneumonia, TB, Skin Lesions, Brain MRI, and Diabetic Retinopathy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_files = {
        "pneumonia": CHECKPOINTS_DIR / "densenet121_best.pt",
        "tb": CHECKPOINTS_DIR / "tb_densenet121_best.pt",
        "skin": CHECKPOINTS_DIR / "skin_densenet121_best.pt",
        "brain": CHECKPOINTS_DIR / "brain_densenet121_best.pt",
        "dr": CHECKPOINTS_DIR / "dr_densenet121_best.pt",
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


@st.cache_resource
def load_router_cached(_device: torch.device):
    return load_modality_router(_device)


modality_router = load_router_cached(device)

# Sidebar controls (no manual disease selection required)
st.sidebar.header("⚙️ System Status")
ready_count = sum(1 for info in models_dict.values() if info["from_ckpt"])
st.sidebar.success(
    f"✓ {ready_count}/{len(models_dict)} Models Ready"
    + (" • Router Active" if modality_router is not None else "")
)
with st.sidebar.expander("View Loaded Checkpoints", expanded=False):
    for t_key, info in models_dict.items():
        label = TASKS[t_key].display_name
        if info["from_ckpt"]:
            st.caption(f"✅ **{label}** (`T={info['temperature']:.2f}`)")
        else:
            st.caption(f"⚠️ **{label}** (untrained preview)")
    if modality_router is not None:
        st.caption("✅ **4-Way Modality Router**")

st.sidebar.divider()
st.sidebar.subheader("🧭 Modality / Task Mode")
modality_mode = st.sidebar.selectbox(
    "Routing Mode",
    [
        "Auto-Detect (All 4 Modalities)",
        "Brain Tumor MRI (4-Class)",
        "Diabetic Retinopathy (5-Class)",
        "Chest X-Ray (Pneumonia + TB)",
        "Skin Lesion (HAM10000 7-Class)",
    ],
)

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
            "Upload ANY medical image (Chest X-Ray, Brain MRI, Retinal Fundus, or Skin Lesion JPG/PNG)",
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
            "Test Brain: glioma",
            "Test Brain: notumor",
            "Test DR: Severe",
            "Test DR: No_DR",
            "Synthetic: PNEUMONIA",
            "Synthetic: TUBERCULOSIS",
            "Synthetic: Melanoma",
            "Synthetic: Brain Glioma",
            "Synthetic: Brain No Tumor",
            "Synthetic: DR Severe",
            "Synthetic: DR No DR",
        ]
        sample_choice = st.selectbox("Or pick a sample image", sample_opts)
        sample_idx = (
            st.number_input("Sample index", min_value=0, max_value=500, value=0, step=1)
            if sample_choice.startswith("Test ")
            else 0
        )

    pil_img = None
    ground_truth_label = None
    sample_forced_modality = None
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
        elif sample_choice.startswith("Test Brain:"):
            cls_name = sample_choice.split(":")[1].strip()
            csv_p = SPLITS_DIR / "brain" / "test.csv"
            if csv_p.exists():
                sub = pd.read_csv(csv_p)
                sub = sub[sub["label"] == cls_name]
                if not sub.empty:
                    row = sub.iloc[int(sample_idx) % len(sub)]
                    if Path(row["path"]).exists():
                        pil_img = Image.open(row["path"]).convert("RGB")
                        ground_truth_label = BRAIN_CLASS_NAMES.get(cls_name, cls_name)
                        sample_forced_modality = "brain_mri"
        elif sample_choice.startswith("Test DR:"):
            cls_name = sample_choice.split(":")[1].strip()
            csv_p = SPLITS_DIR / "dr" / "test.csv"
            if csv_p.exists():
                sub = pd.read_csv(csv_p)
                sub = sub[sub["label"] == cls_name]
                if not sub.empty:
                    row = sub.iloc[int(sample_idx) % len(sub)]
                    if Path(row["path"]).exists():
                        pil_img = Image.open(row["path"]).convert("RGB")
                        ground_truth_label = DR_CLASS_NAMES.get(cls_name, cls_name)
                        sample_forced_modality = "retinal_fundus"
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
        elif sample_choice in ("Synthetic: Brain Glioma", "Synthetic: Brain No Tumor"):
            s_root = DATA_DIR / "sample_brain"
            if not (s_root / "Testing").exists():
                create_synthetic_brain_dataset(s_root)
            cls_name = "glioma" if "Glioma" in sample_choice else "notumor"
            f_list = sorted((s_root / "Testing" / cls_name).glob("*.jpg"))
            if f_list:
                pil_img = Image.open(f_list[0]).convert("RGB")
                ground_truth_label = f"{BRAIN_CLASS_NAMES[cls_name]} (Synthetic)"
                sample_forced_modality = "brain_mri"
        elif sample_choice in ("Synthetic: DR Severe", "Synthetic: DR No DR"):
            s_root = DATA_DIR / "sample_dr"
            if not (s_root / "train.csv").exists():
                create_synthetic_dr_dataset(s_root)
            meta = pd.read_csv(s_root / "train.csv")
            diag_idx = 3 if "Severe" in sample_choice else 0
            row = meta[meta["diagnosis"] == diag_idx].iloc[0]
            pil_img = Image.open(s_root / "train_images" / f"{row['id_code']}.png").convert("RGB")
            ground_truth_label = f"{'Severe NPDR' if diag_idx == 3 else 'No DR'} (Synthetic)"
            sample_forced_modality = "retinal_fundus"

    if pil_img is not None:
        mode_map = {
            "Brain Tumor MRI (4-Class)": "brain_mri",
            "Diabetic Retinopathy (5-Class)": "retinal_fundus",
            "Chest X-Ray (Pneumonia + TB)": "chest_xray",
            "Skin Lesion (HAM10000 7-Class)": "dermoscopy",
        }
        if modality_router is not None:
            auto_modality, route_conf = predict_modality(modality_router, pil_img, device)
            route_desc = f"confidence={route_conf:.1%}"
        else:
            auto_modality, chroma = detect_modality(pil_img)
            route_desc = f"chroma={chroma:.3f}"

        if modality_mode in mode_map:
            modality = mode_map[modality_mode]
        elif sample_forced_modality is not None:
            modality = sample_forced_modality
        else:
            modality = auto_modality

        if modality == "chest_xray":
            st.info(
                f"🔎 **Auto-Detected Modality:** Chest X-Ray ({route_desc}) — "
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

        elif modality in ("brain_mri", "retinal_fundus", "dermoscopy"):
            if modality == "brain_mri":
                t_key = "brain"
                class_name_map = BRAIN_CLASS_NAMES
                banner = (
                    f"🧠 **Auto-Detected Modality:** Brain MRI ({route_desc}) — "
                    "Running **4-Class Brain Tumor Classifier**."
                )
                spinner_msg = "Classifying Brain MRI..."
                abstain_thr = 0.95
                urgent_metric_label = "Tumor Risk (glioma/meningioma/pituitary)"
                entity_label = "Detected Finding"
            elif modality == "retinal_fundus":
                t_key = "dr"
                class_name_map = DR_CLASS_NAMES
                banner = (
                    f"👁️ **Auto-Detected Modality:** Retinal Fundus ({route_desc}) — "
                    "Running **5-Class Diabetic Retinopathy Screening**."
                )
                spinner_msg = "Grading Diabetic Retinopathy..."
                abstain_thr = 1.10
                urgent_metric_label = "Referable DR Risk (Severe / Proliferative)"
                entity_label = "DR Severity Grade"
            else:
                t_key = "skin"
                class_name_map = SKIN_CLASS_NAMES
                banner = (
                    f"🔎 **Auto-Detected Modality:** Skin Lesion / Dermoscopy ({route_desc}) — "
                    "Running **7-Class Skin Lesion Classifier (HAM10000)**."
                )
                spinner_msg = "Classifying 7-class Skin Lesion..."
                abstain_thr = 1.40
                urgent_metric_label = "Malignant Risk (mel/bcc/akiec)"
                entity_label = "Detected Lesion"

            st.info(banner)
            _, eval_tf = get_transforms(
                task=t_key,
                use_clahe=use_clahe,
                use_hair_removal=(use_hair_removal and t_key == "skin"),
            )
            input_tensor = eval_tf(pil_img).unsqueeze(0).to(device)

            m_info = models_dict[t_key]
            with st.spinner(spinner_msg):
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
                entropy_abstain_threshold=abstain_thr,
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
            pred_display = class_name_map.get(t_res.predicted_class, t_res.predicted_class)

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
            c1.metric(entity_label, pred_display)
            c2.metric(urgent_metric_label, f"{t_res.urgent_prob:.1%}")
            c3.metric("Uncertainty (Entropy)", f"{t_res.entropy:.3f} nats")
            c4.metric("Abstain / Needs Review", "YES" if t_res.abstained else "NO")

            cam_model = m_info["model"]
            cam_backbone = m_info["backbone"]
            cam_target_idx = pred_idx
            cam_target_name = m_info["classes"][pred_idx]

            prob_df = pd.DataFrame(
                {
                    "Condition": [class_name_map.get(c, c) for c in m_info["classes"]],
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
            bars_html = ['<div class="prob-card">']
            for idx, row in prob_df.reset_index(drop=True).iterrows():
                pct = float(row["Probability"]) * 100.0
                fill_cls = "prob-fill prob-fill-top" if idx == 0 else "prob-fill"
                bars_html.append(
                    f'<div class="prob-row">'
                    f'<div class="prob-header"><span>{row["Condition"]}</span><span>{pct:.2f}%</span></div>'
                    f'<div class="prob-track"><div class="{fill_cls}" style="width: {max(pct, 1.5):.1f}%;"></div></div>'
                    f'</div>'
                )
            bars_html.append("</div>")
            st.markdown("".join(bars_html), unsafe_allow_html=True)

        st.caption(f"ℹ️ {DISCLAIMER_TEXT}")
    else:
        st.markdown("#### Supported Screening Modalities")
        m_cols = st.columns(4)
        cards = [
            ("🫁 Chest X-Ray", "Simultaneously screens for Pneumonia and Tuberculosis with CLAHE support."),
            ("🧠 Brain MRI", "4-class tumor triage (Glioma, Meningioma, Pituitary, No Tumor) with Grad-CAM."),
            ("🔬 Skin Dermoscopy", "7-class HAM10000 lesion classification with optional hair removal."),
            ("👁️ Retinal Fundus", "5-grade Diabetic Retinopathy screening flagging Severe & Proliferative cases."),
        ]
        for col, (title, desc) in zip(m_cols, cards):
            col.markdown(
                f'<div class="mod-card"><div class="mod-card-title">{title}</div>'
                f'<p class="mod-card-desc">{desc}</p></div>',
                unsafe_allow_html=True,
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
