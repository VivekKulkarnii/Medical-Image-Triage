"""Unit and integration tests for Pneumonia, Tuberculosis (TB), and 7-Class Skin Lesion triage."""

from pathlib import Path

import numpy as np
import torch

from src.calibration import TemperatureScaler, compute_ece, predict_with_mc_dropout
from src.config import BRAIN_CLASSES, DR_CLASSES, SKIN_CLASSES, TB_CLASSES, TrainConfig, TriageConfig
from src.data import (
    create_synthetic_brain_dataset,
    create_synthetic_dataset,
    create_synthetic_dr_dataset,
    create_synthetic_skin_dataset,
    create_synthetic_tb_dataset,
    get_transforms,
    parse_patient_id,
    prepare_splits,
)
from src.evaluate import run_evaluation
from src.explainability import generate_cam_overlay
from src.model import build_model
from src.train import run_training
from src.triage import classify_triage


def test_parse_patient_id():
    assert parse_patient_id(Path("person123_bacteria_456.jpeg")) == "person123"
    assert parse_patient_id(Path("person45_virus_12.jpeg")) == "person45"
    assert parse_patient_id(Path("IM-0115-0001.jpeg")) == "IM-0115"
    assert parse_patient_id(Path("NORMAL2-IM-1427-0001.jpeg")) == "NORMAL2-IM-1427"
    assert parse_patient_id(Path("CHNCXR_0001_1.png")) == "CHNCXR_0001"


def test_leak_free_patient_and_lesion_splits(tmp_path: Path):
    # Pneumonia patient-level split
    pneu_dir = create_synthetic_dataset(tmp_path / "chest_xray")
    tr_p, va_p, te_p = prepare_splits(pneu_dir, tmp_path / "splits_pneu", task="pneumonia")
    assert not tr_p.empty and not va_p.empty and not te_p.empty
    assert len(set(tr_p["patient_id"]) & set(va_p["patient_id"])) == 0

    # TB patient-level split
    tb_dir = create_synthetic_tb_dataset(tmp_path / "tb_chest_xray", n_normal=16, n_tb=16)
    tr_t, va_t, te_t = prepare_splits(tb_dir, tmp_path / "splits_tb", task="tb")
    assert not tr_t.empty and not va_t.empty and not te_t.empty
    assert len(set(tr_t["patient_id"]) & set(va_t["patient_id"])) == 0

    # HAM10000 7-class lesion_id split
    skin_dir = create_synthetic_skin_dataset(tmp_path / "ham10000", samples_per_class=8)
    tr_s, va_s, te_s = prepare_splits(skin_dir, tmp_path / "splits_skin", task="skin")
    assert not tr_s.empty and not va_s.empty and not te_s.empty
    tr_l, va_l, te_l = set(tr_s["lesion_id"]), set(va_s["lesion_id"]), set(te_s["lesion_id"])
    assert len(tr_l & va_l) == 0 and len(tr_l & te_l) == 0 and len(va_l & te_l) == 0


def test_modality_transforms():
    # X-rays must NOT flip horizontally
    for xray_task in ("pneumonia", "tb"):
        tr_tf, ev_tf = get_transforms(task=xray_task)
        assert "RandomHorizontalFlip" not in [type(t).__name__ for t in tr_tf.transforms]
        assert "RandomHorizontalFlip" not in [type(t).__name__ for t in ev_tf.transforms]

    # Skin lesions SHOULD allow flips
    skin_tr, _ = get_transforms(task="skin")
    assert "RandomHorizontalFlip" in [type(t).__name__ for t in skin_tr.transforms]


def test_calibration_and_triage():
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.5], [0.1, 0.2], [3.0, -2.0]])
    labels = torch.tensor([0, 1, 1, 0])
    scaler = TemperatureScaler()
    t = scaler.fit(logits, labels)
    assert 0.05 <= t <= 20.0

    probs = torch.softmax(logits / t, dim=1).numpy()
    ece, _ = compute_ece(probs, labels.numpy(), n_bins=5)
    assert 0.0 <= ece <= 1.0

    cfg = TriageConfig(urgent_threshold=0.70, review_threshold=0.35, entropy_abstain_threshold=0.55)
    res_urg = classify_triage(np.array([0.1, 0.9]), entropy=0.2, cfg=cfg)
    assert res_urg.priority == "URGENT"
    res_rev = classify_triage(np.array([0.5, 0.5]), entropy=0.69, cfg=cfg)
    assert res_rev.priority == "REVIEW"
    assert res_rev.abstained is True
    res_rou = classify_triage(np.array([0.9, 0.1]), entropy=0.2, cfg=cfg)
    assert res_rou.priority == "ROUTINE"

    # 7-class skin triage (mel + bcc + akiec urgent)
    skin_probs = np.array([0.05, 0.05, 0.05, 0.02, 0.75, 0.05, 0.03])
    res_skin = classify_triage(
        skin_probs,
        entropy=0.3,
        cfg=cfg,
        classes=SKIN_CLASSES,
        urgent_classes=["mel", "bcc", "akiec"],
    )
    assert res_skin.predicted_class == "mel"
    assert res_skin.priority == "URGENT"


def test_gradcam_and_mc_dropout():
    model = build_model("densenet121", num_classes=7, pretrained=False, dropout_p=0.2)
    x = torch.randn(1, 3, 224, 224)
    mc = predict_with_mc_dropout(model, x, temperature=1.0, n_passes=4)
    assert mc["probs_mean"].shape == (1, 7)
    assert mc["entropy"].shape == (1,)

    heatmap, overlay = generate_cam_overlay(model, x, target_class=4, method="gradcam")
    assert heatmap.shape == (224, 224)
    assert overlay.shape == (224, 224, 3)


def test_end_to_end_smoke_pneumonia(tmp_path: Path):
    data_dir = create_synthetic_dataset(
        tmp_path / "chest_xray",
        n_train_normal=12,
        n_train_pneumonia=24,
        n_test_normal=6,
        n_test_pneumonia=10,
    )
    cfg = TrainConfig(
        task="pneumonia",
        data_dir=data_dir,
        splits_dir=tmp_path / "splits",
        checkpoints_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "outputs",
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        use_amp=False,
    )
    train_res = run_training(cfg)
    ckpt_path = Path(train_res["checkpoint"])
    assert ckpt_path.exists()

    eval_res = run_evaluation(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        splits_dir=cfg.splits_dir,
        outputs_dir=cfg.outputs_dir,
        num_workers=0,
    )
    assert "test" in eval_res
    assert (cfg.outputs_dir / "confusion_matrix.png").exists()
    assert (cfg.outputs_dir / "roc_pr_curves.png").exists()
    assert (cfg.outputs_dir / "reliability_diagram.png").exists()
    assert (cfg.outputs_dir / "gradcam_gallery.png").exists()


def test_end_to_end_smoke_tb_and_skin(tmp_path: Path):
    # TB smoke test
    tb_dir = create_synthetic_tb_dataset(tmp_path / "tb_data", n_normal=14, n_tb=14)
    tb_cfg = TrainConfig(
        task="tb",
        data_dir=tb_dir,
        splits_dir=tmp_path / "tb_splits",
        checkpoints_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "tb_outputs",
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        use_amp=False,
    )
    tb_train = run_training(tb_cfg)
    tb_eval = run_evaluation(
        checkpoint_path=Path(tb_train["checkpoint"]),
        data_dir=tb_dir,
        splits_dir=tb_cfg.splits_dir,
        outputs_dir=tb_cfg.outputs_dir,
        num_workers=0,
    )
    assert tb_eval["task"] == "tb"
    assert tb_eval["classes"] == TB_CLASSES

    # 7-class Skin Lesion smoke test
    skin_dir = create_synthetic_skin_dataset(tmp_path / "skin_data", samples_per_class=12)
    skin_cfg = TrainConfig(
        task="skin",
        data_dir=skin_dir,
        splits_dir=tmp_path / "skin_splits",
        checkpoints_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "skin_outputs",
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        use_amp=False,
    )
    skin_train = run_training(skin_cfg)
    skin_eval = run_evaluation(
        checkpoint_path=Path(skin_train["checkpoint"]),
        data_dir=skin_dir,
        splits_dir=skin_cfg.splits_dir,
        outputs_dir=skin_cfg.outputs_dir,
        num_workers=0,
    )
    assert skin_eval["task"] == "skin"
    assert skin_eval["classes"] == SKIN_CLASSES
    assert "melanoma_recall" in skin_eval["test"]
    assert (skin_cfg.outputs_dir / "gradcam_gallery.png").exists()


def test_end_to_end_smoke_brain_and_dr(tmp_path: Path):
    # 4-class Brain Tumor MRI smoke test
    brain_dir = create_synthetic_brain_dataset(tmp_path / "brain_data", samples_per_class=8)
    brain_cfg = TrainConfig(
        task="brain",
        data_dir=brain_dir,
        splits_dir=tmp_path / "brain_splits",
        checkpoints_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "brain_outputs",
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        use_amp=False,
    )
    brain_train = run_training(brain_cfg)
    brain_eval = run_evaluation(
        checkpoint_path=Path(brain_train["checkpoint"]),
        data_dir=brain_dir,
        splits_dir=brain_cfg.splits_dir,
        outputs_dir=brain_cfg.outputs_dir,
        num_workers=0,
    )
    assert brain_eval["task"] == "brain"
    assert brain_eval["classes"] == BRAIN_CLASSES
    assert (brain_cfg.outputs_dir / "gradcam_gallery.png").exists()

    # 5-class Diabetic Retinopathy smoke test
    dr_dir = create_synthetic_dr_dataset(tmp_path / "dr_data", samples_per_class=8)
    dr_cfg = TrainConfig(
        task="dr",
        data_dir=dr_dir,
        splits_dir=tmp_path / "dr_splits",
        checkpoints_dir=tmp_path / "checkpoints",
        outputs_dir=tmp_path / "dr_outputs",
        pretrained=False,
        stage1_epochs=1,
        stage2_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        use_amp=False,
    )
    dr_train = run_training(dr_cfg)
    dr_eval = run_evaluation(
        checkpoint_path=Path(dr_train["checkpoint"]),
        data_dir=dr_dir,
        splits_dir=dr_cfg.splits_dir,
        outputs_dir=dr_cfg.outputs_dir,
        num_workers=0,
    )
    assert dr_eval["task"] == "dr"
    assert dr_eval["classes"] == DR_CLASSES
    assert (dr_cfg.outputs_dir / "gradcam_gallery.png").exists()
