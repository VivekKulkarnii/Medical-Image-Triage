"""Model architecture (DenseNet-121 primary + ResNet-50 / EfficientNet-B0 ablations) and losses."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.config import CLASSES


def build_model(
    backbone: str = "densenet121",
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    dropout_p: float = 0.2,
) -> nn.Module:
    """Build classification model with ImageNet weights and a dropout+linear head."""
    backbone = backbone.lower()
    if backbone == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    return model


def get_target_layer(model: nn.Module, backbone: str = "densenet121") -> nn.Module:
    """Return the last convolutional block for Grad-CAM."""
    backbone = backbone.lower()
    if backbone == "densenet121":
        return model.features[-1]
    if backbone == "resnet50":
        return model.layer4[-1]
    if backbone == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported backbone: {backbone}")


def set_backbone_trainable(model: nn.Module, backbone: str, trainable: bool) -> None:
    """Freeze or unfreeze feature extractor parameters for Stage 1 vs Stage 2 training."""
    backbone = backbone.lower()
    if backbone == "densenet121":
        for p in model.features.parameters():
            p.requires_grad = trainable
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif backbone == "resnet50":
        for name, p in model.named_parameters():
            if not name.startswith("fc."):
                p.requires_grad = trainable
    elif backbone == "efficientnet_b0":
        for p in model.features.parameters():
            p.requires_grad = trainable
        for p in model.classifier.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class alpha weights."""

    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal.mean()


def build_criterion(
    loss_type: str = "weighted_ce",
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create loss function for imbalanced classification."""
    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_type == "focal":
        return FocalLoss(weight=class_weights, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
