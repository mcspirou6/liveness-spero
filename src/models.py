"""Model builders (torchvision backbones with a 2-class head)."""

from __future__ import annotations

import torch.nn as nn


def build_model(arch: str = "mobilenet_v3_small", num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    import torchvision.models as M

    arch = arch.lower()
    if arch in ("mobilenet_v3_small", "mobilenetv3_small", "mn3_small"):
        weights = M.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = M.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if arch in ("mobilenet_v3_large", "mobilenetv3_large", "mn3_large"):
        weights = M.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        model = M.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if arch == "resnet18":
        weights = M.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = M.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    import io

    buf = io.BytesIO()
    import torch

    torch.save(model.state_dict(), buf)
    return round(buf.tell() / (1024 * 1024), 2)
