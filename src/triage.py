"""Triage ranking logic: maps calibrated probabilities and uncertainty to URGENT / REVIEW / ROUTINE."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import CLASSES, TriageConfig


@dataclass
class TriageResult:
    predicted_class: str
    urgent_prob: float
    probs_by_class: Dict[str, float] = field(default_factory=dict)
    entropy: float = 0.0
    uncertainty_std: float = 0.0
    abstained: bool = False
    priority: str = "ROUTINE"  # URGENT | REVIEW | ROUTINE
    reason: str = ""

    @property
    def p_normal(self) -> float:
        return self.probs_by_class.get("NORMAL", 0.0)

    @property
    def p_pneumonia(self) -> float:
        return self.probs_by_class.get("PNEUMONIA", self.urgent_prob)


def classify_triage(
    probs: np.ndarray,
    entropy: float,
    uncertainty_std: float = 0.0,
    cfg: TriageConfig = TriageConfig(),
    classes: Optional[List[str]] = None,
    urgent_classes: Optional[List[str]] = None,
) -> TriageResult:
    """Assign triage priority from calibrated probabilities and uncertainty.

    Works for both binary (Pneumonia, TB) and multi-class (7-class Skin Lesion) tasks.
    """
    cls_list = classes if classes is not None else CLASSES
    urg_set = set(urgent_classes) if urgent_classes is not None else {cls_list[-1]}

    probs_by_class = {c: float(probs[i]) for i, c in enumerate(cls_list)}
    urgent_prob = float(sum(probs_by_class[c] for c in cls_list if c in urg_set))
    pred_idx = int(np.argmax(probs))
    pred_class = cls_list[pred_idx]
    abstained = bool(entropy >= cfg.entropy_abstain_threshold)
    urg_label = "/".join(sorted(urg_set))

    if urgent_prob >= cfg.urgent_threshold:
        priority = "URGENT"
        if abstained:
            reason = (
                f"High urgent-class risk ({urg_label}: {urgent_prob:.1%}) with elevated "
                f"uncertainty (entropy={entropy:.3f}); prioritize immediate clinician review."
            )
        else:
            reason = (
                f"High urgent-class risk ({urg_label}: {urgent_prob:.1%} >= "
                f"{cfg.urgent_threshold:.0%})."
            )
    elif abstained:
        priority = "REVIEW"
        reason = (
            f"Model uncertain (entropy={entropy:.3f} >= {cfg.entropy_abstain_threshold:.2f}); "
            "abstained and flagged for human review."
        )
    elif urgent_prob >= cfg.review_threshold:
        priority = "REVIEW"
        reason = (
            f"Borderline urgent-class risk ({urg_label}: {urgent_prob:.1%} >= "
            f"{cfg.review_threshold:.0%}); flagged for clinician review."
        )
    else:
        priority = "ROUTINE"
        reason = f"Low urgent-class risk ({urgent_prob:.1%}) with low uncertainty."

    return TriageResult(
        predicted_class=pred_class,
        urgent_prob=urgent_prob,
        probs_by_class=probs_by_class,
        entropy=float(entropy),
        uncertainty_std=float(uncertainty_std),
        abstained=abstained,
        priority=priority,
        reason=reason,
    )


def tune_triage_thresholds(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    classes: Optional[List[str]] = None,
    urgent_classes: Optional[List[str]] = None,
    target_urgent_sensitivity: float = 0.90,
    target_review_sensitivity: float = 0.97,
) -> Tuple[float, float]:
    """Choose review_threshold and urgent_threshold on validation data to favor high sensitivity."""
    cls_list = classes if classes is not None else CLASSES
    urg_set = set(urgent_classes) if urgent_classes is not None else {cls_list[-1]}
    urg_indices = [i for i, c in enumerate(cls_list) if c in urg_set]

    p_pos = np.sum(val_probs[:, urg_indices], axis=1)
    pos_mask = np.isin(val_labels, urg_indices)
    if not np.any(pos_mask):
        return 0.35, 0.70

    pos_scores = np.sort(p_pos[pos_mask])
    idx_rev = max(0, int(np.floor((1.0 - target_review_sensitivity) * len(pos_scores))))
    review_thr = float(np.clip(pos_scores[idx_rev], 0.15, 0.55))

    idx_urg = max(0, int(np.floor((1.0 - target_urgent_sensitivity) * len(pos_scores))))
    urgent_thr = float(np.clip(pos_scores[idx_urg], max(review_thr + 0.10, 0.50), 0.90))

    return review_thr, urgent_thr


def summarize_triage_counts(
    probs: np.ndarray,
    entropies: np.ndarray,
    cfg: TriageConfig = TriageConfig(),
    classes: Optional[List[str]] = None,
    urgent_classes: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Count URGENT / REVIEW / ROUTINE cases across a dataset."""
    counts = {"URGENT": 0, "REVIEW": 0, "ROUTINE": 0, "ABSTAINED": 0}
    for p, ent in zip(probs, entropies):
        res = classify_triage(
            p,
            float(ent),
            cfg=cfg,
            classes=classes,
            urgent_classes=urgent_classes,
        )
        counts[res.priority] += 1
        if res.abstained:
            counts["ABSTAINED"] += 1
    return counts
