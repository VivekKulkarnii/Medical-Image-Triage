"""Two-stage reproducible training script for DenseNet-121 (Pneumonia, TB, and 7-Class Skin Lesions)."""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.calibration import TemperatureScaler
from src.config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    OUTPUTS_DIR,
    SEED,
    SPLITS_DIR,
    TASKS,
    TrainConfig,
    get_task_spec,
)
from src.data import (
    build_dataloaders,
    compute_class_weights,
    create_synthetic_brain_dataset,
    create_synthetic_dataset,
    create_synthetic_dr_dataset,
    create_synthetic_skin_dataset,
    create_synthetic_tb_dataset,
    prepare_splits,
)
from src.model import build_criterion, build_model, set_backbone_trainable
from src.triage import tune_triage_thresholds


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def collect_logits_and_labels(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run inference over a DataLoader and return (logits, labels) on CPU."""
    model.eval()
    all_logits = []
    all_labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(y.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def compute_macro_auroc(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int = 2,
) -> float:
    """Compute binary or multi-class OvR macro AUROC from logits."""
    probs = F.softmax(logits, dim=1).numpy()
    y_true = labels.numpy()
    unique_cls = np.unique(y_true)
    if len(unique_cls) < 2:
        return 0.5
    if num_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))
    try:
        from sklearn.preprocessing import label_binarize

        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
        aucs = []
        for i in range(num_classes):
            if 0 < np.sum(y_bin[:, i]) < len(y_true):
                aucs.append(float(roc_auc_score(y_bin[:, i], probs[:, i])))
        return float(np.mean(aucs)) if aucs else 0.5
    except ValueError:
        return 0.5


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Train for one epoch and return mean loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    amp_enabled = use_amp and device.type == "cuda"

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        running_loss += float(loss.item()) * bs
        total_samples += bs

    return running_loss / max(total_samples, 1)


def run_training(cfg: TrainConfig) -> Dict:
    """Execute Stage 1 (head-only) and Stage 2 (full fine-tuning) training."""
    set_seed(cfg.seed)
    spec = get_task_spec(cfg.task)
    num_classes = len(spec.classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = prepare_splits(
        data_dir=cfg.data_dir,
        splits_dir=cfg.splits_dir,
        val_size=cfg.val_size,
        seed=cfg.seed,
        task=cfg.task,
    )

    loaders = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        num_workers=cfg.num_workers,
        use_clahe=cfg.use_clahe,
        use_hair_removal=cfg.use_hair_removal,
        use_weighted_sampler=cfg.use_weighted_sampler,
        task=cfg.task,
    )

    class_weights = compute_class_weights(train_df, num_classes=num_classes).to(device)
    criterion = build_criterion(
        loss_type=cfg.loss_type,
        class_weights=class_weights,
        focal_gamma=cfg.focal_gamma,
    )

    model = build_model(
        backbone=cfg.backbone,
        num_classes=num_classes,
        pretrained=cfg.pretrained,
        dropout_p=cfg.dropout_p,
    ).to(device)

    scaler = torch.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))
    best_auroc = -1.0
    ckpt_name = (
        f"{cfg.backbone}_best.pt"
        if cfg.task == "pneumonia"
        else f"{cfg.task}_{cfg.backbone}_best.pt"
    )
    best_ckpt_path = cfg.checkpoints_dir / ckpt_name
    history: List[Dict] = []

    def _save_ckpt(val_auroc_score: float) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "task": cfg.task,
                "classes": spec.classes,
                "urgent_classes": spec.urgent_classes,
                "backbone": cfg.backbone,
                "dropout_p": cfg.dropout_p,
                "best_val_auroc": val_auroc_score,
            },
            best_ckpt_path,
        )

    # Stage 1: train classifier head only
    set_backbone_trainable(model, cfg.backbone, trainable=False)
    opt_s1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.stage1_lr,
        weight_decay=cfg.weight_decay,
    )

    for epoch in range(1, cfg.stage1_epochs + 1):
        tr_loss = train_one_epoch(
            model, loaders["train"], criterion, opt_s1, scaler, device, cfg.use_amp
        )
        val_logits, val_labels = collect_logits_and_labels(model, loaders["val"], device)
        val_auroc = compute_macro_auroc(val_logits, val_labels, num_classes=num_classes)
        history.append(
            {
                "stage": 1,
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_auroc": val_auroc,
            }
        )
        print(
            f"[{cfg.task} | Stage 1 | Epoch {epoch}/{cfg.stage1_epochs}] "
            f"loss={tr_loss:.4f} val_auroc={val_auroc:.4f}"
        )
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            _save_ckpt(best_auroc)

    # Stage 2: unfreeze entire network and fine-tune with cosine/plateau schedule + early stopping
    set_backbone_trainable(model, cfg.backbone, trainable=True)
    opt_s2 = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.stage2_lr,
        weight_decay=cfg.weight_decay,
    )
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=max(cfg.stage2_epochs, 1)
        )
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt_s2, mode="max", factor=0.5, patience=2
        )

    patience_counter = 0
    for epoch in range(1, cfg.stage2_epochs + 1):
        tr_loss = train_one_epoch(
            model, loaders["train"], criterion, opt_s2, scaler, device, cfg.use_amp
        )
        val_logits, val_labels = collect_logits_and_labels(model, loaders["val"], device)
        val_auroc = compute_macro_auroc(val_logits, val_labels, num_classes=num_classes)

        if cfg.scheduler == "cosine":
            sched.step()
        else:
            sched.step(val_auroc)

        history.append(
            {
                "stage": 2,
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_auroc": val_auroc,
            }
        )
        print(
            f"[{cfg.task} | Stage 2 | Epoch {epoch}/{cfg.stage2_epochs}] "
            f"loss={tr_loss:.4f} val_auroc={val_auroc:.4f}"
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            patience_counter = 0
            _save_ckpt(best_auroc)
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stopping_patience:
                print(f"Early stopping triggered at Stage 2 epoch {epoch}.")
                break

    # Load best checkpoint and fit temperature scaling + triage thresholds on validation set
    if not best_ckpt_path.exists():
        _save_ckpt(max(best_auroc, 0.5))
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_logits, val_labels = collect_logits_and_labels(model, loaders["val"], device)

    temp_scaler = TemperatureScaler()
    temperature = temp_scaler.fit(val_logits, val_labels)
    calibrated_probs = F.softmax(val_logits / temperature, dim=1).numpy()
    review_thr, urgent_thr = tune_triage_thresholds(
        calibrated_probs,
        val_labels.numpy(),
        classes=spec.classes,
        urgent_classes=spec.urgent_classes,
    )

    ckpt["temperature"] = temperature
    ckpt["review_threshold"] = review_thr
    ckpt["urgent_threshold"] = urgent_thr
    torch.save(ckpt, best_ckpt_path)

    history_path = cfg.outputs_dir / f"{cfg.task}_{cfg.backbone}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": cfg.task,
                "best_val_auroc": best_auroc,
                "temperature": temperature,
                "review_threshold": review_thr,
                "urgent_threshold": urgent_thr,
                "history": history,
            },
            f,
            indent=2,
        )

    print(
        f"Training complete ({cfg.task}). Best val AUROC={best_auroc:.4f}, "
        f"T={temperature:.3f}, thresholds=(review={review_thr:.2f}, urgent={urgent_thr:.2f})"
    )
    return {
        "checkpoint": str(best_ckpt_path),
        "best_val_auroc": best_auroc,
        "temperature": temperature,
        "review_threshold": review_thr,
        "urgent_threshold": urgent_thr,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Medical Image Triage model")
    parser.add_argument(
        "--task",
        type=str,
        default="pneumonia",
        choices=list(TASKS.keys()),
        help="Task to train: pneumonia, tb, skin, brain, or dr.",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument(
        "--backbone",
        type=str,
        default="densenet121",
        choices=["densenet121", "resnet50", "efficientnet_b0"],
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=3)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else 2))
    parser.add_argument("--loss", type=str, default="weighted_ce", choices=["weighted_ce", "focal"])
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--hair-removal", action="store_true")
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument(
        "--sample-data",
        action="store_true",
        help="Generate and train on synthetic sample data if Kaggle dataset is not present.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spec = get_task_spec(args.task)

    if args.sample_data:
        sample_root = DATA_DIR / f"sample_{args.task}"
        if args.task == "pneumonia":
            data_dir = create_synthetic_dataset(sample_root)
        elif args.task == "tb":
            data_dir = create_synthetic_tb_dataset(sample_root)
        elif args.task == "brain":
            data_dir = create_synthetic_brain_dataset(sample_root)
        elif args.task == "dr":
            data_dir = create_synthetic_dr_dataset(sample_root)
        else:
            data_dir = create_synthetic_skin_dataset(sample_root)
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

    cfg = TrainConfig(
        task=args.task,
        data_dir=data_dir,
        splits_dir=splits_dir,
        checkpoints_dir=args.checkpoints_dir,
        outputs_dir=outputs_dir,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        loss_type=args.loss,
        use_clahe=args.clahe,
        use_hair_removal=args.hair_removal,
        use_weighted_sampler=args.weighted_sampler,
    )
    run_training(cfg)
