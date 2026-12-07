"""Deep segmentation architectures (torchvision) + checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch import nn

Arch = Literal["deeplabv3_mobilenetv3", "fcn_resnet50"]


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(arch: Arch, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """COCO/VOC-pretrained torchvision model with fresh 2-class heads."""
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights,
        FCN_ResNet50_Weights,
        deeplabv3_mobilenet_v3_large,
        fcn_resnet50,
    )
    from torchvision.models.segmentation.deeplabv3 import DeepLabHead
    from torchvision.models.segmentation.fcn import FCNHead

    if arch == "deeplabv3_mobilenetv3":
        w = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        m = deeplabv3_mobilenet_v3_large(weights=w, weights_backbone=None, aux_loss=True)
        m.classifier = DeepLabHead(960, num_classes)
        m.aux_classifier = FCNHead(40, num_classes)
    elif arch == "fcn_resnet50":
        w = FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        m = fcn_resnet50(weights=w, weights_backbone=None, aux_loss=True)
        m.classifier = FCNHead(2048, num_classes)
        m.aux_classifier = FCNHead(1024, num_classes)
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return m


def save_checkpoint(
    path: Path, model: nn.Module, optimizer, epoch: int, val_miou: float, config: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_miou": val_miou,
            "config": config,
        },
        path,
    )


def load_for_inference(
    path: Path, arch: Arch | None = None, dev: torch.device | None = None
) -> tuple[nn.Module, dict]:
    """Load a checkpoint (seed format) for inference; aux head is dropped."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    arch = arch or cfg.get("arch", "deeplabv3_mobilenetv3")
    model = build_model(arch, cfg.get("num_classes", 2), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.aux_classifier = None
    model = model.to(dev or device()).eval()
    return model, ckpt
