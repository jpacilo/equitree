"""Training loop for the deep segmentation models (seed champion recipe).

CrossEntropy on the main head only, Adam, ReduceLROnPlateau on val mIoU,
early stopping, best-by-val-mIoU checkpoint. Optional gradient accumulation
(FCN-ResNet50 used batch 8 x 2 on Apple MPS).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from equitree.config import SegmentationConfig
from equitree.schemas.segmentation import ModelCard, SegmentationMetrics
from equitree.segmentation.data import SegmentationDataset
from equitree.segmentation.metrics import ConfusionMatrix
from equitree.segmentation.models import build_model, device, save_checkpoint

log = logging.getLogger(__name__)


def _run_epoch(model, loader, criterion, dev, optimizer=None, accumulation_steps: int = 1, k: int = 2):
    train = optimizer is not None
    model.train(train)
    cm = ConfusionMatrix(k)
    total = 0.0
    if train:
        optimizer.zero_grad()
    with torch.set_grad_enabled(train):
        for i, (x, y) in enumerate(tqdm(loader, desc="train" if train else "eval", leave=False)):
            x, y = x.to(dev), y.to(dev)
            out = model(x)["out"]
            loss = criterion(out, y)
            if train:
                (loss / accumulation_steps).backward()
                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
                    optimizer.step()
                    optimizer.zero_grad()
            total += loss.item()
            cm.update(out.argmax(1).cpu().numpy(), y.cpu().numpy())
    return cm.compute(loss=total / max(len(loader), 1))


def evaluate(
    model: nn.Module, images: np.ndarray, masks: np.ndarray, batch_size: int = 16
) -> SegmentationMetrics:
    dev = next(model.parameters()).device
    loader = DataLoader(SegmentationDataset(images, masks), batch_size=batch_size, shuffle=False)
    return _run_epoch(model, loader, nn.CrossEntropyLoss(), dev)


def train_model(
    cfg: SegmentationConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    out_path: Path,
    tracker=None,
) -> ModelCard:
    torch.manual_seed(cfg.seed)
    dev = device()
    full = SegmentationDataset(x_train, y_train)
    n_train = int((1 - cfg.val_split) * len(full))
    tr, va = random_split(
        full, [n_train, len(full) - n_train], generator=torch.Generator().manual_seed(cfg.seed)
    )
    tr_loader = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True)
    va_loader = DataLoader(va, batch_size=cfg.batch_size, shuffle=False)

    model = build_model(cfg.arch, cfg.num_classes).to(dev)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    config = cfg.model_dump()

    best, best_epoch, best_val, stale = -1.0, 0, None, 0
    for epoch in range(1, cfg.num_epochs + 1):
        tm = _run_epoch(model, tr_loader, criterion, dev, opt, cfg.accumulation_steps, cfg.num_classes)
        vm = _run_epoch(model, va_loader, criterion, dev, k=cfg.num_classes)
        sched.step(vm.miou)
        log.info(
            "epoch %02d  train loss %.4f mIoU %.4f | val loss %.4f mIoU %.4f",
            epoch,
            tm.loss,
            tm.miou,
            vm.loss,
            vm.miou,
        )
        if tracker:
            tracker.log(
                {
                    "epoch": epoch,
                    **{f"train/{k}": v for k, v in tm.model_dump().items() if isinstance(v, float)},
                    **{f"val/{k}": v for k, v in vm.model_dump().items() if isinstance(v, float)},
                }
            )
        if vm.miou > best:
            best, best_epoch, best_val, stale = vm.miou, epoch, vm, 0
            save_checkpoint(out_path, model, opt, epoch, vm.miou, config)
        else:
            stale += 1
            if stale >= cfg.early_stopping_patience:
                log.info("early stopping at epoch %d", epoch)
                break

    ckpt = torch.load(out_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test = evaluate(model, x_test, y_test, cfg.batch_size)
    return ModelCard(
        name=cfg.arch,
        family="deep_learning",
        description={
            "deeplabv3_mobilenetv3": "DeepLabV3 + MobileNetV3-Large (COCO/VOC-pretrained), 2-class head",
            "fcn_resnet50": "FCN + ResNet-50 (COCO/VOC-pretrained), 2-class head",
        }[cfg.arch],
        config=config,
        n_train=len(tr),
        n_val=len(va),
        n_test=len(x_test),
        best_epoch=best_epoch,
        val_metrics=best_val,
        test_metrics=test,
        artifact=str(out_path.name),
    )
