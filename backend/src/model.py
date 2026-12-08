"""MobileNetV3-Small transfer learning model and device utilities.

Architecture overview:
- `features`: A stack of inverted residual blocks with depthwise separable
  convolutions, Squeeze-and-Excitation (SE) channel attention, and Hard-Swish
  activations, pretrained on ImageNet-1K (1,000 classes).
- `avgpool`: Global average pooling collapsing spatial dimensions to 1x1.
- `classifier`: Two-layer MLP head (Linear -> Hardswish -> Dropout -> Linear).
  We replace the final Linear layer (1024 -> 1000) with (1024 -> num_classes=10).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def get_device() -> torch.device:
    """Automatically select CUDA GPU, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_mobilenet_v3_small(
    num_classes: int = 10,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build MobileNetV3-Small for food classification via transfer learning.

    Args:
        num_classes: Number of target food categories (10 for NutriVision AI).
        pretrained: Load ImageNet-1K pretrained weights for feature extraction.
        freeze_backbone: Freeze `model.features` so only the classifier head
            is trained initially, preventing catastrophic forgetting and speeding
            up convergence on a small dataset.
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace the final classification layer (in_features=1024 -> num_classes).
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_last_feature_block(model: nn.Module) -> None:
    """Unfreeze the final convolutional block (`features[-1]`) for fine-tuning.

    Fine-tuning the top feature block with a smaller learning rate allows the
    network to adapt high-level ImageNet textures/shapes to food photography.
    """
    for param in model.features[-1].parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
