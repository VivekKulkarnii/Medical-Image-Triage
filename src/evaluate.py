"""Evaluation suite: AUROC, per-class recall, sensitivity/specificity, calibration, external validation, and Grad-CAM gallery."""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.calibration import (
    compute_ece,
    plot_reliability_diagram,
    predict_with_mc_dropout,
)
from src.config import (
    CHECKPOINTS_DIR,
    CLASSES,
    DATA_DIR,
    OUTPUTS_DIR,
    SPLITS_DIR,
    TASKS,
    TriageConfig,
    get_task_spec,
)
from src.data import (
    MedicalImageDataset,
    get_transforms,
    prepare_splits,
    scan_folder_to_df,
)
from src.explainability import save_gradcam_gallery
from src.model import build_model
from src.triage import classify_triage, summarize_triage_counts


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: Path,
    classes: List[str] = CLASSES,
) -> None:
    n_cls = len(classes)
    fig_size = (5.5, 4.8) if n_cls <= 3 else (7.5, 6.5)
    fig, ax = plt.subplots(figsize=fig_size)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n_cls),
        yticks=np.arange(n_cls),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    if n_cls > 3:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_and_pr(
    y_true: np.ndarray,
    probs: np.ndarray,
    save_path: Path,
    classes: List[str] = CLASSES,
) -> Dict[str, float]:
    n_cls = len(classes)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    if n_cls == 2:
        p_pos = probs[:, 1]
        fpr, tpr, _ = roc_curve(y_true, p_pos)
        roc_auc = float(auc(fpr, tpr))
        precision, recall, _ = precision_recall_curve(y_true, p_pos)
        pr_auc = float(auc(recall, precision))
        axes[0].plot(fpr, tpr, lw=2, label=f"{classes[1]} (AUC = {roc_auc:.4f})")
        axes[1].plot(recall, precision, lw=2, label=f"{classes[1]} (AUC = {pr_auc:.4f})")
    else:
        y_bin = label_binarize(y_true, classes=list(range(n_cls)))
        roc_aucs = []
        pr_aucs = []
        for i, cls_name in enumerate(classes):
            if np.sum(y_bin[:, i]) == 0 or np.sum(y_bin[:, i]) == len(y_true):
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            r_auc = float(auc(fpr, tpr))
            roc_aucs.append(r_auc)
            axes[0].plot(fpr, tpr, lw=1.6, label=f"{cls_name} ({r_auc:.3f})")

            prec, rec, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
            p_auc = float(auc(rec, prec))
            pr_aucs.append(p_auc)
            axes[1].plot(rec, prec, lw=1.6, label=f"{cls_name} ({p_auc:.3f})")
        roc_auc = float(np.mean(roc_aucs)) if roc_aucs else 0.5
        pr_auc = float(np.mean(pr_aucs)) if pr_aucs else 0.0

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title(f"ROC Curve (Macro AUC = {roc_auc:.4f})")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-Recall Curve (Macro AUC = {pr_auc:.4f})")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return {"roc_auc": roc_auc, "pr_auc": pr_auc}


@torch.no_grad()
def evaluate_dataframe(
    model: torch.nn.Module,
    df: pd.DataFrame,
    eval_tf,
    device: torch.device,
    temperature: float,
    triage_cfg: TriageConfig,
    classes: List[str] = CLASSES,
    urgent_classes: Optional[List[str]] = None,
    batch_size: int = 64,
    num_workers: int = 0,
) -> Dict:
    """Run deterministic + MC Dropout inference on a DataFrame and compute all metrics."""
    ds = MedicalImageDataset(df, eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    raw_logits_list = []
    mc_probs_list = []
    mc_entropies_list = []
    labels_list = []

    for x, y in loader:
        x = x.to(device)
        model.eval()
        logits = model(x)
        raw_logits_list.append(logits.cpu())
        mc_out = predict_with_mc_dropout(
            model,
            x,
            temperature=temperature,
            n_passes=triage_cfg.mc_dropout_passes,
        )
        mc_probs_list.append(mc_out["probs_mean"])
        mc_entropies_list.append(mc_out["entropy"])
        labels_list.append(y.numpy())

    raw_logits = torch.cat(raw_logits_list, dim=0)
    probs_before = F.softmax(raw_logits, dim=1).numpy()
    probs_after = np.concatenate(mc_probs_list, axis=0)
    entropies = np.concatenate(mc_entropies_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0)
    y_pred = np.argmax(probs_after, axis=1)

    n_cls = len(classes)
    label_indices = list(range(n_cls))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    accuracy = float(np.mean(y_pred == y_true)) if len(y_true) > 0 else 0.0

    per_class_auroc: Dict[str, Optional[float]] = {}
    if n_cls == 2:
        auroc = (
            float(roc_auc_score(y_true, probs_after[:, 1]))
            if len(np.unique(y_true)) > 1
            else 0.5
        )
        per_class_auroc[classes[0]] = auroc
        per_class_auroc[classes[1]] = auroc
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / max(tp + fn, 1))
        specificity = float(tn / max(tn + fp, 1))
        precision = float(tp / max(tp + fp, 1))
        f1 = float((2 * tp) / max(2 * tp + fp + fn, 1))
    else:
        y_bin = label_binarize(y_true, classes=label_indices)
        valid_aucs = []
        for i, c in enumerate(classes):
            if np.sum(y_bin[:, i]) > 0 and np.sum(y_bin[:, i]) < len(y_true):
                c_auc = float(roc_auc_score(y_bin[:, i], probs_after[:, i]))
                per_class_auroc[c] = c_auc
                valid_aucs.append(c_auc)
            else:
                per_class_auroc[c] = None
        auroc = float(np.mean(valid_aucs)) if valid_aucs else 0.5
        # Macro sensitivity/specificity/precision/f1 across classes
        sens_list, spec_list, prec_list, f1_list = [], [], [], []
        total = cm.sum()
        for i in range(n_cls):
            tp_i = cm[i, i]
            fn_i = cm[i, :].sum() - tp_i
            fp_i = cm[:, i].sum() - tp_i
            tn_i = total - tp_i - fn_i - fp_i
            sens_list.append(tp_i / max(tp_i + fn_i, 1))
            spec_list.append(tn_i / max(tn_i + fp_i, 1))
            prec_list.append(tp_i / max(tp_i + fp_i, 1))
            f1_list.append((2 * tp_i) / max(2 * tp_i + fp_i + fn_i, 1))
        sensitivity = float(np.mean(sens_list))
        specificity = float(np.mean(spec_list))
        precision = float(np.mean(prec_list))
        f1 = float(np.mean(f1_list))

    ece_before, _ = compute_ece(probs_before, y_true)
    ece_after, _ = compute_ece(probs_after, y_true)
    triage_counts = summarize_triage_counts(
        probs_after,
        entropies,
        cfg=triage_cfg,
        classes=classes,
        urgent_classes=urgent_classes,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "n_samples": int(len(y_true)),
        "auroc": auroc,
        "per_class_auroc": per_class_auroc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        # Backwards-compatible aliases
        "sensitivity_pneumonia": sensitivity,
        "specificity_normal": specificity,
        "precision_pneumonia": precision,
        "f1_pneumonia": f1,
        "accuracy": accuracy,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "confusion_matrix": cm.tolist(),
        "triage_counts": triage_counts,
        "classification_report": report,
    }
    if "mel" in report:
        metrics["melanoma_recall"] = float(report["mel"]["recall"])

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs_before": probs_before,
        "probs_after": probs_after,
        "entropies": entropies,
        "metrics": metrics,
    }


def run_evaluation(
    checkpoint_path: Path,
    data_dir: Path,
    splits_dir: Path,
    outputs_dir: Path,
    external_dir: Optional[Path] = None,
    use_clahe: bool = False,
    use_hair_removal: bool = False,
    num_workers: int = 0,
    task: Optional[str] = None,
) -> Dict:
    """Evaluate a saved checkpoint on test split (+ optional external dataset) and save artifacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    resolved_task = task or ckpt.get("task", "pneumonia")
    spec = get_task_spec(resolved_task)
    classes = ckpt.get("classes", spec.classes)
    urgent_classes = ckpt.get("urgent_classes", spec.urgent_classes)
    backbone = ckpt.get("backbone", "densenet121")
    dropout_p = ckpt.get("dropout_p", 0.2)
    temperature = float(ckpt.get("temperature", 1.0))

    triage_cfg = TriageConfig(
        review_threshold=float(ckpt.get("review_threshold", 0.35)),
        urgent_threshold=float(ckpt.get("urgent_threshold", 0.70)),
    )

    model = build_model(
        backbone=backbone,
        num_classes=len(classes),
        pretrained=False,
        dropout_p=dropout_p,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    _, eval_tf = get_transforms(
        task=resolved_task,
        use_clahe=use_clahe,
        use_hair_removal=use_hair_removal,
    )
    _, _, test_df = prepare_splits(
        data_dir=data_dir,
        splits_dir=splits_dir,
        task=resolved_task,
    )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    res = evaluate_dataframe(
        model=model,
        df=test_df,
        eval_tf=eval_tf,
        device=device,
        temperature=temperature,
        triage_cfg=triage_cfg,
        classes=classes,
        urgent_classes=urgent_classes,
        num_workers=num_workers,
    )

    plot_confusion_matrix(
        np.array(res["metrics"]["confusion_matrix"]),
        outputs_dir / "confusion_matrix.png",
        classes=classes,
    )
    plot_roc_and_pr(
        res["y_true"],
        res["probs_after"],
        outputs_dir / "roc_pr_curves.png",
        classes=classes,
    )
    plot_reliability_diagram(
        res["probs_before"],
        res["probs_after"],
        res["y_true"],
        outputs_dir / "reliability_diagram.png",
    )

    # Build Grad-CAM gallery of correct, incorrect, and uncertain cases
    gallery_records = []
    for idx, row in test_df.iterrows():
        t_res = classify_triage(
            res["probs_after"][idx],
            float(res["entropies"][idx]),
            cfg=triage_cfg,
            classes=classes,
            urgent_classes=urgent_classes,
        )
        true_idx = int(res["y_true"][idx])
        pred_idx = int(res["y_pred"][idx])
        if t_res.abstained:
            cat = "uncertain"
        elif pred_idx == true_idx:
            cat = "correct"
        else:
            cat = "incorrect"
        gallery_records.append(
            {
                "path": row["path"],
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "urgent_prob": t_res.urgent_prob,
                "entropy": float(res["entropies"][idx]),
                "category": cat,
            }
        )

    save_gradcam_gallery(
        model=model,
        records=gallery_records,
        transform=eval_tf,
        save_path=outputs_dir / "gradcam_gallery.png",
        device=device,
        backbone=backbone,
        classes=classes,
    )

    summary = {"task": resolved_task, "classes": classes, "test": res["metrics"]}

    if external_dir is not None and external_dir.exists():
        ext_df = scan_folder_to_df(external_dir, classes=classes)
        if not ext_df.empty:
            ext_res = evaluate_dataframe(
                model=model,
                df=ext_df,
                eval_tf=eval_tf,
                device=device,
                temperature=temperature,
                triage_cfg=triage_cfg,
                classes=classes,
                urgent_classes=urgent_classes,
                num_workers=num_workers,
            )
            summary["external"] = ext_res["metrics"]
            summary["external_auroc_drop"] = (
                res["metrics"]["auroc"] - ext_res["metrics"]["auroc"]
            )

    summary_path = outputs_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Evaluation complete ({resolved_task}). Test AUROC={res['metrics']['auroc']:.4f}, "
        f"Sensitivity={res['metrics']['sensitivity']:.4f}, "
        f"Specificity={res['metrics']['specificity']:.4f}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Medical Image Triage model")
    parser.add_argument(
        "--task",
        type=str,
        default="pneumonia",
        choices=list(TASKS.keys()),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--external-dir", type=Path, default=None)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--hair-removal", action="store_true")
    parser.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else 2))
    parser.add_argument("--sample-data", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spec = get_task_spec(args.task)
    ckpt_name = "densenet121_best.pt" if args.task == "pneumonia" else f"{args.task}_densenet121_best.pt"
    checkpoint = args.checkpoint if args.checkpoint is not None else (CHECKPOINTS_DIR / ckpt_name)

    if args.sample_data:
        sample_root = DATA_DIR / f"sample_{args.task}"
        data_dir = sample_root
        splits_dir = sample_root / "splits"
    else:
        data_dir = args.data_dir if args.data_dir is not None else spec.default_data_dir
        splits_dir = (
            args.splits_dir
            if args.splits_dir is not None
            else (SPLITS_DIR if args.task == "pneumonia" else SPLITS_DIR / args.task)
        )

    outputs_dir = (
        args.outputs_dir
        if args.outputs_dir is not None
        else (OUTPUTS_DIR if args.task == "pneumonia" else OUTPUTS_DIR / args.task)
    )

    run_evaluation(
        checkpoint_path=checkpoint,
        data_dir=data_dir,
        splits_dir=splits_dir,
        outputs_dir=outputs_dir,
        external_dir=args.external_dir,
        use_clahe=args.clahe,
        use_hair_removal=args.hair_removal,
        num_workers=args.num_workers,
        task=args.task,
    )
