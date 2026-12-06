"""Grad-CAM, Grad-CAM++, and Score-CAM explainability + gallery generation."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.model import get_target_layer

CAM_METHODS = {
    "gradcam": GradCAM,
    "gradcam++": GradCAMPlusPlus,
    "scorecam": ScoreCAM,
}


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to float32 RGB image in [0, 1]."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    img = img * std + mean
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_cam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    method: str = "gradcam",
    backbone: str = "densenet121",
    image_weight: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute CAM heatmap and RGB overlay for a single (1, 3, H, W) tensor.

    Returns:
        heatmap: (H, W) float array in [0, 1]
        overlay: (H, W, 3) uint8 RGB image
    """
    method_key = method.lower()
    if method_key not in CAM_METHODS:
        raise ValueError(f"Unsupported CAM method '{method}'. Choose from {list(CAM_METHODS)}.")

    model.eval()
    target_layer = get_target_layer(model, backbone=backbone)
    cam_cls = CAM_METHODS[method_key]

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with cam_cls(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    rgb_float = denormalize_image(input_tensor[0])
    overlay = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True,
        image_weight=image_weight,
    )
    return grayscale_cam, overlay


def compare_cam_methods(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    backbone: str = "densenet121",
) -> Dict[str, np.ndarray]:
    """Generate overlays for Grad-CAM, Grad-CAM++, and Score-CAM on the same input."""
    overlays = {}
    for method in ["gradcam", "gradcam++", "scorecam"]:
        _, overlay = generate_cam_overlay(
            model=model,
            input_tensor=input_tensor,
            target_class=target_class,
            method=method,
            backbone=backbone,
        )
        overlays[method] = overlay
    return overlays


def save_gradcam_gallery(
    model: nn.Module,
    records: List[Dict],
    transform,
    save_path: Path,
    device: torch.device,
    backbone: str = "densenet121",
    max_per_category: int = 3,
    classes: Optional[List[str]] = None,
) -> None:
    """Create a visual gallery of correct, incorrect, and uncertain Grad-CAM cases.

    Each item in `records` should contain:
        path, true_idx, pred_idx, urgent_prob (or p_pneumonia), entropy, category
    """
    cls_list = classes if classes is not None else CLASSES
    categories = ["correct", "incorrect", "uncertain"]
    selected: List[Dict] = []
    for cat in categories:
        cat_items = [r for r in records if r["category"] == cat][:max_per_category]
        selected.extend(cat_items)

    if not selected:
        return

    n_cols = min(max_per_category, max(1, len(selected)))
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, rec in zip(axes_flat, selected):
        img = Image.open(rec["path"]).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        _, overlay = generate_cam_overlay(
            model=model,
            input_tensor=x,
            target_class=int(rec["pred_idx"]),
            method="gradcam",
            backbone=backbone,
        )
        ax.imshow(overlay)
        true_name = cls_list[int(rec["true_idx"])]
        pred_name = cls_list[int(rec["pred_idx"])]
        prob_val = rec.get("urgent_prob", rec.get("p_pneumonia", 0.0))
        ax.set_title(
            f"[{rec['category'].upper()}]\n"
            f"True: {true_name} | Pred: {pred_name}\n"
            f"P(Urgent)={prob_val:.2f} | H={rec['entropy']:.2f}",
            fontsize=9,
        )

    fig.suptitle("Grad-CAM Gallery: Correct, Incorrect & Uncertain Cases", fontsize=13)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
