"""Probability calibration (temperature scaling, ECE, reliability diagrams) and MC Dropout uncertainty."""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling module: logits / T."""

    def __init__(self, initial_temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        t = torch.clamp(self.temperature, min=0.05, max=20.0)
        return logits / t

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        """Fit temperature T on validation logits by minimizing NLL."""
        device = logits.device
        self.to(device)
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=100)

        def _eval():
            optimizer.zero_grad()
            loss = nll(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(_eval)
        return float(torch.clamp(self.temperature, min=0.05, max=20.0).item())


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE) and bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = np.zeros(n_bins)
    bin_confs = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins, dtype=int)

    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        bin_counts[i] = count
        if count > 0:
            bin_accs[i] = float(np.mean(accuracies[in_bin]))
            bin_confs[i] = float(np.mean(confidences[in_bin]))
            ece += (count / max(n, 1)) * abs(bin_accs[i] - bin_confs[i])

    return float(ece), {
        "bin_boundaries": bin_boundaries,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def plot_reliability_diagram(
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    labels: np.ndarray,
    save_path: Path,
    n_bins: int = 10,
) -> Tuple[float, float]:
    """Save side-by-side reliability diagrams before and after temperature scaling."""
    ece_before, stats_before = compute_ece(probs_before, labels, n_bins=n_bins)
    ece_after, stats_after = compute_ece(probs_after, labels, n_bins=n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, stats, title, ece in [
        (axes[0], stats_before, f"Before Calibration (ECE = {ece_before:.4f})", ece_before),
        (axes[1], stats_after, f"After Temp. Scaling (ECE = {ece_after:.4f})", ece_after),
    ]:
        boundaries = stats["bin_boundaries"]
        widths = np.diff(boundaries)
        centers = boundaries[:-1] + widths / 2
        ax.bar(
            centers,
            stats["bin_accs"],
            width=widths * 0.9,
            alpha=0.75,
            edgecolor="black",
            label="Accuracy",
        )
        ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle("Reliability Diagrams", fontsize=13)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return ece_before, ece_after


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm in eval mode while enabling Dropout layers for MC Dropout."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def predict_with_mc_dropout(
    model: nn.Module,
    x: torch.Tensor,
    temperature: float = 1.0,
    n_passes: int = 15,
) -> Dict[str, np.ndarray]:
    """Run T stochastic forward passes with MC Dropout to estimate probabilities and entropy.

    Returns:
        probs_mean: (B, C) mean calibrated probabilities
        probs_std: (B, C) std across MC passes
        entropy: (B,) predictive entropy in nats
    """
    enable_mc_dropout(model)
    t = max(float(temperature), 0.05)
    all_probs = []
    for _ in range(n_passes):
        logits = model(x) / t
        probs = F.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())

    stacked = np.stack(all_probs, axis=0)  # (T, B, C)
    probs_mean = np.mean(stacked, axis=0)
    probs_std = np.std(stacked, axis=0)
    eps = 1e-8
    entropy = -np.sum(probs_mean * np.log(np.clip(probs_mean, eps, 1.0)), axis=1)
    model.eval()

    return {
        "probs_mean": probs_mean,
        "probs_std": probs_std,
        "entropy": entropy,
    }
