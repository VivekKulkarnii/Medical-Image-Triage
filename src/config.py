"""Central configuration for Medical Image Triage with Explainability (Pneumonia, TB, Skin Lesions)."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHEST_XRAY_DIR = DATA_DIR / "chest_xray"
TB_XRAY_DIR = DATA_DIR / "tb_chest_xray"
HAM10000_DIR = DATA_DIR / "ham10000"
BRAIN_MRI_DIR = DATA_DIR / "brain_mri"
DR_DIR = DATA_DIR / "diabetic_retinopathy"
SPLITS_DIR = PROJECT_ROOT / "splits"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLE_DATA_DIR = DATA_DIR / "sample_chest_xray"

# Default Pneumonia constants (kept for backward compatibility)
CLASSES: List[str] = ["NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

SKIN_CLASSES: List[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SKIN_CLASS_NAMES: Dict[str, str] = {
    "akiec": "Actinic keratoses (akiec)",
    "bcc": "Basal cell carcinoma (bcc)",
    "bkl": "Benign keratosis-like lesions (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic nevi (nv)",
    "vasc": "Vascular lesions (vasc)",
}
TB_CLASSES: List[str] = ["NORMAL", "TUBERCULOSIS"]

BRAIN_CLASSES: List[str] = ["glioma", "meningioma", "notumor", "pituitary"]
BRAIN_CLASS_NAMES: Dict[str, str] = {
    "glioma": "Glioma Tumor (glioma)",
    "meningioma": "Meningioma Tumor (meningioma)",
    "notumor": "No Tumor (notumor)",
    "pituitary": "Pituitary Tumor (pituitary)",
}

DR_CLASSES: List[str] = ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]
DR_CLASS_NAMES: Dict[str, str] = {
    "No_DR": "No Diabetic Retinopathy (0)",
    "Mild": "Mild NPDR (1)",
    "Moderate": "Moderate NPDR (2)",
    "Severe": "Severe NPDR (3)",
    "Proliferative_DR": "Proliferative DR (4)",
}

# ImageNet normalization (must be identical at train and test time)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_SIZE: int = 224
RESIZE_SIZE: int = 256

SEED: int = 42

DISCLAIMER_TEXT = (
    "DISCLAIMER: This is an academic research and learning prototype only. "
    "It must NOT be used for clinical diagnosis, medical decision-making, or patient care."
)


@dataclass(frozen=True)
class TaskSpec:
    """Task-specific metadata for dataset loading, augmentation, and triage."""

    name: str
    display_name: str
    classes: List[str]
    urgent_classes: List[str]
    default_data_dir: Path
    is_xray: bool
    modality: str


TASKS: Dict[str, TaskSpec] = {
    "pneumonia": TaskSpec(
        name="pneumonia",
        display_name="Chest X-Ray: Pneumonia",
        classes=CLASSES,
        urgent_classes=["PNEUMONIA"],
        default_data_dir=CHEST_XRAY_DIR,
        is_xray=True,
        modality="chest_xray",
    ),
    "tb": TaskSpec(
        name="tb",
        display_name="Chest X-Ray: Tuberculosis (TB)",
        classes=TB_CLASSES,
        urgent_classes=["TUBERCULOSIS"],
        default_data_dir=TB_XRAY_DIR,
        is_xray=True,
        modality="chest_xray",
    ),
    "skin": TaskSpec(
        name="skin",
        display_name="Skin Lesion: 7-Class (HAM10000)",
        classes=SKIN_CLASSES,
        urgent_classes=["mel", "bcc", "akiec"],
        default_data_dir=HAM10000_DIR,
        is_xray=False,
        modality="dermoscopy",
    ),
    "brain": TaskSpec(
        name="brain",
        display_name="Brain MRI: Tumor (4-Class)",
        classes=BRAIN_CLASSES,
        urgent_classes=["glioma", "meningioma", "pituitary"],
        default_data_dir=BRAIN_MRI_DIR,
        is_xray=False,
        modality="brain_mri",
    ),
    "dr": TaskSpec(
        name="dr",
        display_name="Retinal Fundus: Diabetic Retinopathy (5-Class)",
        classes=DR_CLASSES,
        urgent_classes=["Severe", "Proliferative_DR"],
        default_data_dir=DR_DIR,
        is_xray=False,
        modality="retinal_fundus",
    ),
}


def get_task_spec(task: str) -> TaskSpec:
    key = task.lower()
    if key not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASKS)}.")
    return TASKS[key]


@dataclass
class TrainConfig:
    """Hyperparameters and paths for two-stage DenseNet-121 training."""

    task: str = "pneumonia"
    data_dir: Path = CHEST_XRAY_DIR
    splits_dir: Path = SPLITS_DIR
    checkpoints_dir: Path = CHECKPOINTS_DIR
    outputs_dir: Path = OUTPUTS_DIR
    backbone: str = "densenet121"  # densenet121 | resnet50 | efficientnet_b0
    pretrained: bool = True
    dropout_p: float = 0.2
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 0 if os.name == "nt" else 2
    stage1_epochs: int = 3
    stage1_lr: float = 1e-3
    stage2_epochs: int = 20
    stage2_lr: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    scheduler: str = "cosine"  # cosine | plateau
    loss_type: str = "weighted_ce"  # weighted_ce | focal
    focal_gamma: float = 2.0
    use_clahe: bool = False
    use_hair_removal: bool = False
    use_weighted_sampler: bool = False
    use_amp: bool = True
    val_size: float = 0.15
    seed: int = SEED


@dataclass
class TriageConfig:
    """Thresholds for mapping calibrated probabilities & uncertainty to triage tiers."""

    # Urgent-class probability >= urgent_threshold -> URGENT
    urgent_threshold: float = 0.70
    # Urgent-class probability >= review_threshold -> REVIEW
    review_threshold: float = 0.35
    # Predictive entropy (nats) above which we abstain / flag REVIEW
    entropy_abstain_threshold: float = 0.55
    mc_dropout_passes: int = 15
