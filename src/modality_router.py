"""Lightweight 4-class medical image modality router (Chest X-Ray, Brain MRI, Dermoscopy, Retinal Fundus)."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

from src.config import CHECKPOINTS_DIR, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED, SPLITS_DIR

MODALITY_CLASSES: List[str] = ["chest_xray", "brain_mri", "dermoscopy", "retinal_fundus"]


def get_router_train_transform() -> T.Compose:
    """Training transform with strong color jitter so the router generalizes across raw and filtered scans."""
    return T.Compose(
        [
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.45, hue=0.15),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_router_transform() -> T.Compose:
    """Deterministic preprocessing transform for the modality router."""
    return T.Compose(
        [
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_router_model(
    num_classes: int = len(MODALITY_CLASSES),
    pretrained: bool = True,
    arch: Optional[str] = None,
) -> nn.Module:
    """Build a classifier for modality routing (densenet121 or mobilenet_v3_small)."""
    if arch == "densenet121" or (arch is None and pretrained):
        try:
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            model = models.densenet121(weights=weights)
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
            return model
        except Exception:
            if arch == "densenet121":
                raise
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


class _RouterDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform: T.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def _collect_modality_samples(max_per_modality: int = 150, seed: int = SEED) -> List[Tuple[str, int]]:
    rng = np.random.default_rng(seed)
    split_sources: Dict[str, List[Path]] = {
        "chest_xray": [SPLITS_DIR / "train.csv", SPLITS_DIR / "tb" / "train.csv"],
        "brain_mri": [SPLITS_DIR / "brain" / "train.csv"],
        "dermoscopy": [SPLITS_DIR / "skin" / "train.csv"],
        "retinal_fundus": [SPLITS_DIR / "dr" / "train.csv"],
    }

    all_samples: List[Tuple[str, int]] = []
    for mod_idx, mod_name in enumerate(MODALITY_CLASSES):
        paths: List[str] = []
        for csv_path in split_sources[mod_name]:
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                paths.extend(df["path"].astype(str).tolist())
        if not paths:
            raise FileNotFoundError(
                f"No split CSVs found for modality '{mod_name}' under {SPLITS_DIR}."
            )
        rng.shuffle(paths)
        chosen = [p for p in paths[: max_per_modality * 2] if Path(p).exists()][:max_per_modality]
        for p in chosen:
            all_samples.append((p, mod_idx))
    return all_samples


def train_modality_router(
    checkpoint_path: Path = CHECKPOINTS_DIR / "modality_router.pt",
    max_per_modality: int = 300,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 5e-4,
    seed: int = SEED,
) -> Dict:
    """Train and save the 4-class modality router checkpoint."""
    torch.manual_seed(seed)
    samples = _collect_modality_samples(max_per_modality=max_per_modality, seed=seed)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)

    val_n = max(1, int(0.2 * len(samples)))
    val_samples = [samples[i] for i in indices[:val_n]]
    train_samples = [samples[i] for i in indices[val_n:]]

    train_tf = get_router_train_transform()
    val_tf = get_router_transform()
    train_loader = DataLoader(_RouterDataset(train_samples, train_tf), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_RouterDataset(val_samples, val_tf), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_router_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += int((preds == y).sum().item())
                total += len(y)
        val_acc = correct / max(1, total)
        print(f"[ModalityRouter] Epoch {epoch}/{epochs} | val_acc={val_acc:.4f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    arch = "densenet121" if hasattr(model, "features") and "DenseNet" in type(model).__name__ else "mobilenet_v3_small"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state or model.state_dict(),
            "classes": MODALITY_CLASSES,
            "arch": arch,
            "val_acc": best_acc,
        },
        checkpoint_path,
    )
    print(f"Saved modality router to {checkpoint_path} (val_acc={best_acc:.4f})")
    return {"checkpoint": str(checkpoint_path), "val_acc": best_acc}


def load_modality_router(
    device: torch.device,
    checkpoint_path: Path = CHECKPOINTS_DIR / "modality_router.pt",
) -> Optional[Dict]:
    """Load the trained modality router checkpoint if present."""
    if not checkpoint_path.exists():
        return None
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = ckpt.get("classes", MODALITY_CLASSES)
    state_dict = ckpt["model_state_dict"]
    arch = ckpt.get("arch") or ("densenet121" if "classifier.weight" in state_dict else "mobilenet_v3_small")
    model = build_router_model(num_classes=len(classes), pretrained=False, arch=arch)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return {"model": model, "classes": classes, "transform": get_router_transform()}


def _is_raw_retinal_fundus(pil_img: Image.Image) -> bool:
    """Detect raw color retinal fundus scans (bright colored circular interior + black corners)."""
    rgb = np.asarray(pil_img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    c = 14
    corners = [rgb[:c, :c], rgb[:c, -c:], rgb[-c:, :c], rgb[-c:, -c:]]
    corner_bright = max(float(np.mean(patch)) for patch in corners)
    center = rgb[32:96, 32:96]
    center_chroma = float(np.mean(np.max(center, axis=2) - np.min(center, axis=2)))
    center_bright = float(np.mean(center))
    return corner_bright < 0.10 and center_chroma >= 0.06 and center_bright > 0.15


@torch.no_grad()
def predict_modality(
    router_bundle: Dict,
    pil_img: Image.Image,
    device: torch.device,
) -> Tuple[str, float]:
    """Predict medical image modality and confidence score."""
    tensor = router_bundle["transform"](pil_img.convert("RGB")).unsqueeze(0).to(device)
    logits = router_bundle["model"](tensor)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    pred_mod, conf = router_bundle["classes"][idx], float(probs[idx])
    if pred_mod == "dermoscopy" and _is_raw_retinal_fundus(pil_img):
        return "retinal_fundus", max(0.95, conf)
    return pred_mod, conf


if __name__ == "__main__":
    train_modality_router()
