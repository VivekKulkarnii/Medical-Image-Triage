"""Dataset preparation, leak-free patient/lesion-level splitting, and PyTorch DataLoaders."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from src.config import (
    BRAIN_CLASSES,
    CLASSES,
    DR_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RESIZE_SIZE,
    SEED,
    SKIN_CLASSES,
    TB_CLASSES,
    get_task_spec,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_patient_id(filepath: Path) -> str:
    """Extract patient/group ID from Chest X-Ray filename to prevent data leakage.

    Examples:
        person123_bacteria_456.jpeg -> person123
        person45_virus_12.jpeg -> person45
        IM-0115-0001.jpeg -> IM-0115
        NORMAL2-IM-1427-0001.jpeg -> NORMAL2-IM-1427
        CHNCXR_0001_0.png -> CHNCXR_0001
        MCUCXR_0001_0.png -> MCUCXR_0001
    """
    stem = filepath.stem
    m_person = re.match(r"^(person\d+)_", stem, re.IGNORECASE)
    if m_person:
        return m_person.group(1).lower()

    m_normal = re.match(r"^((?:NORMAL\d*-)?IM-\d+)", stem, re.IGNORECASE)
    if m_normal:
        return m_normal.group(1).upper()

    m_tb = re.match(r"^((?:CHNCXR|MCUCXR)_\d+)", stem, re.IGNORECASE)
    if m_tb:
        return m_tb.group(1).upper()

    return stem


class ApplyCLAHE:
    """Apply Contrast Limited Adaptive Histogram Equalization to a PIL image."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("L"))
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
        )
        enhanced = clahe.apply(arr)
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


class ApplyHairRemoval:
    """Simple DullRazor-style morphological hair removal for dermoscopy images."""

    def __init__(self, kernel_size: int = 9):
        self.kernel_size = kernel_size

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.kernel_size, self.kernel_size)
        )
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
        cleaned = cv2.inpaint(rgb, mask, 1, cv2.INPAINT_TELEA)
        return Image.fromarray(cleaned)


def get_transforms(
    task: str = "pneumonia",
    use_clahe: bool = False,
    use_hair_removal: bool = False,
) -> Tuple[T.Compose, T.Compose]:
    """Return (train_transform, eval_transform) with identical normalization."""
    spec = get_task_spec(task)
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if spec.is_xray:
        train_steps: List = [T.Grayscale(num_output_channels=3)]
        eval_steps: List = [T.Grayscale(num_output_channels=3)]

        if use_clahe:
            clahe = ApplyCLAHE()
            train_steps.append(clahe)
            eval_steps.append(clahe)

        # No horizontal flip for chest X-rays (anatomically wrong)
        train_steps.extend(
            [
                T.Resize((RESIZE_SIZE, RESIZE_SIZE)),
                T.RandomCrop(IMAGE_SIZE),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ToTensor(),
                norm,
            ]
        )
        eval_steps.extend(
            [
                T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                T.ToTensor(),
                norm,
            ]
        )
    elif spec.modality == "brain_mri":
        # Brain MRI: grayscale 3-channel, optional CLAHE, bilateral flip & mild rotation
        train_steps = [T.Grayscale(num_output_channels=3)]
        eval_steps = [T.Grayscale(num_output_channels=3)]

        if use_clahe:
            clahe = ApplyCLAHE()
            train_steps.append(clahe)
            eval_steps.append(clahe)

        train_steps.extend(
            [
                T.Resize((RESIZE_SIZE, RESIZE_SIZE)),
                T.RandomCrop(IMAGE_SIZE),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(brightness=0.15, contrast=0.15),
                T.ToTensor(),
                norm,
            ]
        )
        eval_steps.extend(
            [
                T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                T.ToTensor(),
                norm,
            ]
        )
    else:
        # Dermoscopy (Skin lesions) & Retinal Fundus (DR): flips, rotation, color jitter
        train_steps = []
        eval_steps = []
        if use_hair_removal and spec.modality == "dermoscopy":
            hr = ApplyHairRemoval()
            train_steps.append(hr)
            eval_steps.append(hr)

        train_steps.extend(
            [
                T.Resize((RESIZE_SIZE, RESIZE_SIZE)),
                T.RandomCrop(IMAGE_SIZE),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.ToTensor(),
                norm,
            ]
        )
        eval_steps.extend(
            [
                T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                T.ToTensor(),
                norm,
            ]
        )

    return T.Compose(train_steps), T.Compose(eval_steps)


def scan_folder_to_df(
    folder: Path,
    classes: List[str] = CLASSES,
) -> pd.DataFrame:
    """Scan a class-subfolder directory into a DataFrame (case-insensitive folder match)."""
    rows = []
    if not folder.exists():
        return pd.DataFrame(columns=["path", "label", "y", "patient_id"])

    class_to_idx = {c: i for i, c in enumerate(classes)}
    existing_dirs = {d.name.upper(): d for d in folder.iterdir() if d.is_dir()}

    for cls_name in classes:
        cls_dir = existing_dirs.get(cls_name.upper())
        if cls_dir is None:
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append(
                    {
                        "path": str(p.resolve()),
                        "label": cls_name,
                        "y": class_to_idx[cls_name],
                        "patient_id": parse_patient_id(p),
                    }
                )
    return pd.DataFrame(rows)


def _prepare_ham10000_splits(
    data_dir: Path,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load HAM10000_metadata.csv and split by lesion_id (70% train / 15% val / 15% test)."""
    meta_path = data_dir / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"HAM10000_metadata.csv not found under {data_dir}. "
            "Download HAM10000 or run with --sample-data."
        )

    df = pd.read_csv(meta_path)
    part_dirs = sorted(data_dir.glob("HAM10000_images_part_*"))
    if part_dirs:
        paths = {
            p.stem: str(p.resolve())
            for d in part_dirs
            for p in d.glob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        }
    else:
        paths = {
            p.stem: str(p.resolve())
            for p in data_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }

    df["path"] = df["image_id"].map(paths)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"No HAM10000 image files matched metadata under {data_dir}.")

    class_to_idx = {c: i for i, c in enumerate(SKIN_CLASSES)}
    df["label"] = df["dx"]
    df["y"] = df["dx"].map(class_to_idx)
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    df["patient_id"] = df["lesion_id"].astype(str)

    g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(g1.split(df, y=df["y"], groups=df["lesion_id"]))
    tmp_df = df.iloc[tmp_idx].reset_index(drop=True)

    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_idx, te_idx = next(g2.split(tmp_df, y=tmp_df["y"], groups=tmp_df["lesion_id"]))

    train_df = df.iloc[tr_idx].reset_index(drop=True)
    val_df = tmp_df.iloc[va_idx].reset_index(drop=True)
    test_df = tmp_df.iloc[te_idx].reset_index(drop=True)

    # Verify zero lesion_id leakage
    tr_lesions = set(train_df["lesion_id"])
    va_lesions = set(val_df["lesion_id"])
    te_lesions = set(test_df["lesion_id"])
    if (tr_lesions & va_lesions) or (tr_lesions & te_lesions) or (va_lesions & te_lesions):
        raise RuntimeError("Lesion leakage detected across HAM10000 splits.")

    return train_df, val_df, test_df


def _prepare_folder_xray_splits(
    data_dir: Path,
    classes: List[str],
    val_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare patient-level splits for folder-based datasets (Pneumonia, TB, Brain MRI, DR)."""
    train_dir = next((data_dir / name for name in ("train", "Training") if (data_dir / name).exists()), None)
    test_dir = next((data_dir / name for name in ("test", "Testing") if (data_dir / name).exists()), None)
    val_dir = next((data_dir / name for name in ("val", "Validation") if (data_dir / name).exists()), None)

    if train_dir is not None:
        train_orig = scan_folder_to_df(train_dir, classes=classes)
        val_orig = scan_folder_to_df(val_dir, classes=classes) if val_dir is not None else pd.DataFrame()
        test_df = scan_folder_to_df(test_dir, classes=classes) if test_dir is not None else pd.DataFrame()
        pool_df = pd.concat([train_orig, val_orig], ignore_index=True)

        if pool_df.empty:
            raise FileNotFoundError(f"No training images found under {data_dir}.")

        if test_df.empty:
            g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            tr_idx, tmp_idx = next(g1.split(pool_df, y=pool_df["y"], groups=pool_df["patient_id"]))
            tmp_df = pool_df.iloc[tmp_idx].reset_index(drop=True)
            g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
            va_idx, te_idx = next(g2.split(tmp_df, y=tmp_df["y"], groups=tmp_df["patient_id"]))
            train_df = pool_df.iloc[tr_idx].reset_index(drop=True)
            val_df = tmp_df.iloc[va_idx].reset_index(drop=True)
            test_df = tmp_df.iloc[te_idx].reset_index(drop=True)
        else:
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
            tr_idx, va_idx = next(splitter.split(pool_df, y=pool_df["y"], groups=pool_df["patient_id"]))
            train_df = pool_df.iloc[tr_idx].reset_index(drop=True)
            val_df = pool_df.iloc[va_idx].reset_index(drop=True)
            test_df = test_df.reset_index(drop=True)
    else:
        # Flat class subfolders (e.g. data/tb_chest_xray/{NORMAL,TUBERCULOSIS}/)
        all_df = scan_folder_to_df(data_dir, classes=classes)
        if all_df.empty:
            raise FileNotFoundError(f"No images found under {data_dir}.")
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, tmp_idx = next(g1.split(all_df, y=all_df["y"], groups=all_df["patient_id"]))
        tmp_df = all_df.iloc[tmp_idx].reset_index(drop=True)
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        va_idx, te_idx = next(g2.split(tmp_df, y=tmp_df["y"], groups=tmp_df["patient_id"]))
        train_df = all_df.iloc[tr_idx].reset_index(drop=True)
        val_df = tmp_df.iloc[va_idx].reset_index(drop=True)
        test_df = tmp_df.iloc[te_idx].reset_index(drop=True)

    overlap = set(train_df["patient_id"]).intersection(set(val_df["patient_id"]))
    if overlap:
        raise RuntimeError(f"Patient leakage detected between train and val: {overlap}")

    return train_df, val_df, test_df


def _prepare_dr_splits(
    data_dir: Path,
    classes: List[str],
    val_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare splits for Diabetic Retinopathy (APTOS train.csv+images OR class subfolders)."""
    csv_path = data_dir / "train.csv"
    img_root = next(
        (
            cand
            for cand in (
                data_dir / "train_images",
                data_dir / "gaussian_filtered_images" / "gaussian_filtered_images",
                data_dir / "gaussian_filtered_images",
            )
            if cand.exists()
        ),
        None,
    )
    if csv_path.exists() and img_root is not None:
        meta = pd.read_csv(csv_path)
        if "id_code" not in meta.columns or "diagnosis" not in meta.columns:
            raise ValueError(f"Expected 'id_code' and 'diagnosis' columns in {csv_path}.")
        img_lookup = {
            p.stem: p.resolve()
            for p in img_root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        rows = []
        for _, row in meta.iterrows():
            img_id = str(row["id_code"])
            diag_idx = int(row["diagnosis"])
            if img_id in img_lookup and 0 <= diag_idx < len(classes):
                rows.append(
                    {
                        "path": str(img_lookup[img_id]),
                        "label": classes[diag_idx],
                        "y": diag_idx,
                        "patient_id": img_id,
                    }
                )
        all_df = pd.DataFrame(rows)
        if all_df.empty:
            raise FileNotFoundError(f"No matching DR images found under {img_root}.")
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, tmp_idx = next(g1.split(all_df, y=all_df["y"], groups=all_df["patient_id"]))
        tmp_df = all_df.iloc[tmp_idx].reset_index(drop=True)
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        va_idx, te_idx = next(g2.split(tmp_df, y=tmp_df["y"], groups=tmp_df["patient_id"]))
        return (
            all_df.iloc[tr_idx].reset_index(drop=True),
            tmp_df.iloc[va_idx].reset_index(drop=True),
            tmp_df.iloc[te_idx].reset_index(drop=True),
        )

    return _prepare_folder_xray_splits(
        data_dir=data_dir,
        classes=classes,
        val_size=val_size,
        seed=seed,
    )


def prepare_splits(
    data_dir: Path,
    splits_dir: Path,
    val_size: float = 0.15,
    seed: int = SEED,
    force_recreate: bool = False,
    task: str = "pneumonia",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create or load leak-free patient/lesion-level train/val/test CSV splits."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    if (
        not force_recreate
        and train_csv.exists()
        and val_csv.exists()
        and test_csv.exists()
    ):
        return (
            pd.read_csv(train_csv),
            pd.read_csv(val_csv),
            pd.read_csv(test_csv),
        )

    spec = get_task_spec(task)
    if spec.name == "skin":
        train_df, val_df, test_df = _prepare_ham10000_splits(data_dir=data_dir, seed=seed)
    elif spec.name == "dr":
        train_df, val_df, test_df = _prepare_dr_splits(
            data_dir=data_dir,
            classes=spec.classes,
            val_size=val_size,
            seed=seed,
        )
    else:
        train_df, val_df, test_df = _prepare_folder_xray_splits(
            data_dir=data_dir,
            classes=spec.classes,
            val_size=val_size,
            seed=seed,
        )

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    return train_df, val_df, test_df


class MedicalImageDataset(Dataset):
    """PyTorch Dataset backed by a split DataFrame."""

    def __init__(self, df: pd.DataFrame, transform: T.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), int(row["y"])


# Backwards-compatible alias
ChestXRayDataset = MedicalImageDataset


def compute_class_weights(train_df: pd.DataFrame, num_classes: int = len(CLASSES)) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced CrossEntropyLoss."""
    counts = train_df["y"].value_counts().sort_index()
    total = float(counts.sum())
    weights = [total / (num_classes * float(counts.get(i, 1))) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    num_workers: int = 0,
    use_clahe: bool = False,
    use_hair_removal: bool = False,
    use_weighted_sampler: bool = False,
    task: str = "pneumonia",
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders."""
    train_tf, eval_tf = get_transforms(
        task=task,
        use_clahe=use_clahe,
        use_hair_removal=use_hair_removal,
    )

    train_ds = MedicalImageDataset(train_df, train_tf)
    val_ds = MedicalImageDataset(val_df, eval_tf)
    test_ds = MedicalImageDataset(test_df, eval_tf)

    if use_weighted_sampler:
        counts = train_df["y"].value_counts().to_dict()
        sample_w = np.array([1.0 / max(counts.get(int(y), 1), 1) for y in train_df["y"].values])
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=len(train_df),
            replacement=True,
        )
        train_dl = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_dl = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    val_dl = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {"train": train_dl, "val": val_dl, "test": test_dl}


def create_synthetic_dataset(
    root_dir: Path,
    n_train_normal: int = 20,
    n_train_pneumonia: int = 60,
    n_test_normal: int = 10,
    n_test_pneumonia: int = 20,
    seed: int = SEED,
) -> Path:
    """Generate a lightweight synthetic Chest X-ray (Pneumonia) dataset for smoke tests & demoing."""
    rng = np.random.default_rng(seed)

    def _make_xray_image(is_pneumonia: bool) -> Image.Image:
        img = np.zeros((256, 256), dtype=np.float32)
        yy, xx = np.ogrid[:256, :256]
        left_lung = ((xx - 85) / 42) ** 2 + ((yy - 128) / 78) ** 2 <= 1.0
        right_lung = ((xx - 171) / 42) ** 2 + ((yy - 128) / 78) ** 2 <= 1.0
        img[left_lung | right_lung] = 0.25
        for y_rib in range(60, 200, 22):
            band = (np.abs(yy - y_rib) < 4) & (left_lung | right_lung)
            img[band] += 0.12
        if is_pneumonia:
            cx = int(rng.choice([85, 171]))
            cy = int(rng.integers(120, 175))
            patch = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 26 ** 2
            img[patch] += 0.45
        noise = rng.normal(0.0, 0.04, size=(256, 256)).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)
        return Image.fromarray((img * 255).astype(np.uint8), mode="L")

    splits_spec = {
        "train": [("NORMAL", n_train_normal), ("PNEUMONIA", n_train_pneumonia)],
        "val": [("NORMAL", 4), ("PNEUMONIA", 4)],
        "test": [("NORMAL", n_test_normal), ("PNEUMONIA", n_test_pneumonia)],
    }

    for split_name, class_counts in splits_spec.items():
        for cls_name, count in class_counts:
            cls_dir = root_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                if cls_name == "PNEUMONIA":
                    patient_num = (i // 2) + 1
                    fname = f"person{split_name}_{patient_num}_bacteria_{i}.jpeg"
                else:
                    fname = f"IM-{split_name}-{i:04d}-0001.jpeg"
                _make_xray_image(cls_name == "PNEUMONIA").save(cls_dir / fname)

    return root_dir


def create_synthetic_tb_dataset(
    root_dir: Path,
    n_normal: int = 30,
    n_tb: int = 30,
    seed: int = SEED,
) -> Path:
    """Generate a lightweight synthetic Tuberculosis Chest X-ray dataset."""
    rng = np.random.default_rng(seed)

    def _make_tb_xray(is_tb: bool) -> Image.Image:
        img = np.zeros((256, 256), dtype=np.float32)
        yy, xx = np.ogrid[:256, :256]
        left_lung = ((xx - 85) / 42) ** 2 + ((yy - 128) / 78) ** 2 <= 1.0
        right_lung = ((xx - 171) / 42) ** 2 + ((yy - 128) / 78) ** 2 <= 1.0
        img[left_lung | right_lung] = 0.25
        if is_tb:
            # Upper-lobe apical nodules/cavitation pattern
            cx = int(rng.choice([85, 171]))
            cy = int(rng.integers(72, 105))
            patch = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 20 ** 2
            img[patch] += 0.50
        noise = rng.normal(0.0, 0.04, size=(256, 256)).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)
        return Image.fromarray((img * 255).astype(np.uint8), mode="L")

    for cls_name, count in [("NORMAL", n_normal), ("TUBERCULOSIS", n_tb)]:
        cls_dir = root_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            prefix = "CHNCXR" if cls_name == "TUBERCULOSIS" else "MCUCXR"
            patient_num = (i // 2) + 1
            tag = 1 if cls_name == "TUBERCULOSIS" else 0
            fname = f"{prefix}_{patient_num:04d}_{tag}_{i}.png"
            _make_tb_xray(cls_name == "TUBERCULOSIS").save(cls_dir / fname)

    return root_dir


def create_synthetic_skin_dataset(
    root_dir: Path,
    samples_per_class: int = 8,
    seed: int = SEED,
) -> Path:
    """Generate a lightweight synthetic HAM10000-formatted 7-class skin lesion dataset."""
    rng = np.random.default_rng(seed)
    img_dir = root_dir / "HAM10000_images_part_1"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Distinct synthetic color/shape signatures per lesion class
    class_colors = {
        "akiec": (0.75, 0.45, 0.45),
        "bcc": (0.80, 0.55, 0.60),
        "bkl": (0.55, 0.40, 0.30),
        "df": (0.65, 0.45, 0.40),
        "mel": (0.20, 0.15, 0.15),
        "nv": (0.45, 0.30, 0.25),
        "vasc": (0.75, 0.18, 0.22),
    }

    rows = []
    idx = 0
    for cls_name in SKIN_CLASSES:
        r_c, g_c, b_c = class_colors[cls_name]
        for i in range(samples_per_class):
            lesion_id = f"HAM_{cls_name}_{i // 2:04d}"
            image_id = f"ISIC_{idx:07d}"
            idx += 1

            yy, xx = np.ogrid[:256, :256]
            img = np.ones((256, 256, 3), dtype=np.float32)
            img[:, :, 0] *= 0.85
            img[:, :, 1] *= 0.72
            img[:, :, 2] *= 0.64

            radius = int(rng.integers(32, 65))
            lesion_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= radius ** 2
            img[lesion_mask, 0] = r_c
            img[lesion_mask, 1] = g_c
            img[lesion_mask, 2] = b_c
            noise = rng.normal(0.0, 0.03, size=(256, 256, 3)).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)
            Image.fromarray((img * 255).astype(np.uint8)).save(img_dir / f"{image_id}.jpg")

            rows.append(
                {
                    "lesion_id": lesion_id,
                    "image_id": image_id,
                    "dx": cls_name,
                    "dx_type": "histo",
                    "age": 45.0,
                    "sex": "female",
                    "localization": "back",
                }
            )

    pd.DataFrame(rows).to_csv(root_dir / "HAM10000_metadata.csv", index=False)
    return root_dir


def create_synthetic_brain_dataset(
    root_dir: Path,
    samples_per_class: int = 8,
    seed: int = SEED,
) -> Path:
    """Generate a lightweight synthetic 4-class Brain Tumor MRI dataset."""
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:256, :256]
    skull_mask = (((xx - 128) / 85.0) ** 2 + ((yy - 128) / 100.0) ** 2) <= 1.0
    brain_mask = (((xx - 128) / 76.0) ** 2 + ((yy - 128) / 90.0) ** 2) <= 1.0

    for split_name, count in (("Training", samples_per_class), ("Testing", max(2, samples_per_class // 2))):
        for cls_name in BRAIN_CLASSES:
            cls_dir = root_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = np.zeros((256, 256), dtype=np.float32) + 0.04
                img[skull_mask] = 0.72
                img[brain_mask] = 0.38
                if cls_name == "glioma":
                    tumor = ((xx - 100) ** 2 + (yy - 105) ** 2) <= 22 ** 2
                    img[tumor] = 0.85
                elif cls_name == "meningioma":
                    tumor = ((xx - 168) ** 2 + (yy - 95) ** 2) <= 18 ** 2
                    img[tumor] = 0.88
                elif cls_name == "pituitary":
                    tumor = ((xx - 128) ** 2 + (yy - 155) ** 2) <= 14 ** 2
                    img[tumor] = 0.90
                noise = rng.normal(0.0, 0.03, size=(256, 256)).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)
                rgb = np.stack([img, img, img], axis=-1)
                Image.fromarray((rgb * 255).astype(np.uint8)).save(cls_dir / f"Br_{cls_name}_{split_name}_{i:03d}.jpg")

    return root_dir


def create_synthetic_dr_dataset(
    root_dir: Path,
    samples_per_class: int = 8,
    seed: int = SEED,
) -> Path:
    """Generate a lightweight synthetic APTOS-formatted 5-class Diabetic Retinopathy dataset."""
    rng = np.random.default_rng(seed)
    img_dir = root_dir / "train_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    yy, xx = np.ogrid[:256, :256]
    retina_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= 105 ** 2
    optic_disc = ((xx - 175) ** 2 + (yy - 128) ** 2) <= 18 ** 2

    rows = []
    idx = 0
    for diag_idx, _cls_name in enumerate(DR_CLASSES):
        for i in range(samples_per_class):
            id_code = f"dr_{diag_idx}_{i:04d}"
            idx += 1
            img = np.zeros((256, 256, 3), dtype=np.float32)
            img[retina_mask, 0] = 0.72
            img[retina_mask, 1] = 0.30
            img[retina_mask, 2] = 0.12
            img[optic_disc, 0] = 0.95
            img[optic_disc, 1] = 0.78
            img[optic_disc, 2] = 0.35

            # Add synthetic lesions proportional to DR severity grade
            for _ in range(diag_idx * 4):
                cx = int(rng.integers(55, 195))
                cy = int(rng.integers(55, 195))
                spot = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (3 + diag_idx) ** 2
                if diag_idx >= 3:
                    # Bright exudate + dark hemorrhage
                    img[spot, 0] = 0.95
                    img[spot, 1] = 0.90
                    img[spot, 2] = 0.30
                else:
                    img[spot, 0] = 0.35
                    img[spot, 1] = 0.08
                    img[spot, 2] = 0.05

            noise = rng.normal(0.0, 0.025, size=(256, 256, 3)).astype(np.float32)
            img = np.clip(img + noise, 0.0, 1.0)
            Image.fromarray((img * 255).astype(np.uint8)).save(img_dir / f"{id_code}.png")
            rows.append({"id_code": id_code, "diagnosis": diag_idx})

    pd.DataFrame(rows).to_csv(root_dir / "train.csv", index=False)
    return root_dir
