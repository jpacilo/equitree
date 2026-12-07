"""Labelled SVI masks (Roboflow export) and image preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    imgs = [
        p
        for p in split_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.stem.endswith("_mask")
    ]
    pairs = []
    for img in imgs:
        for ext in (".png", ".jpg", ".jpeg"):
            m = split_dir / f"{img.stem}_mask{ext}"
            if m.exists():
                pairs.append((img, m))
                break
    if not pairs:
        raise FileNotFoundError(f"no image/mask pairs in {split_dir}")
    return sorted(pairs, key=lambda x: str(x[0]))  # deterministic order (matches seed)


def load_split(labels_dir: Path, split: str, size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Images ``(N, H, W, 3) uint8`` and binary masks ``(N, H, W) uint8`` (1 = vegetation)."""
    xs, ys = [], []
    for img_p, mask_p in _pairs(labels_dir / split):
        img = Image.open(img_p).convert("RGB")
        mask = Image.open(mask_p)
        if size:
            img = img.resize((size, size), Image.BILINEAR)
            mask = mask.resize((size, size), Image.NEAREST)
        xs.append(np.asarray(img))
        ys.append((np.asarray(mask) > 0).astype(np.uint8))
    return np.stack(xs), np.stack(ys)


def holdout_indices(n: int, val_frac: float, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Train/val index split used by the classical baselines (np.random.seed(42) shuffle)."""
    idx = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(idx)
    n_train = int((1 - val_frac) * n)
    return idx[:n_train], idx[n_train:]


def to_tensor(images: np.ndarray):
    """uint8 ``(N, H, W, 3)`` or ``(H, W, 3)`` -> ImageNet-normalised float tensor ``(N, 3, H, W)``."""
    import torch

    x = torch.from_numpy(np.array(images, copy=True)).float() / 255.0
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x = x.permute(0, 3, 1, 2)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class SegmentationDataset:
    """torch Dataset over in-memory numpy arrays."""

    def __init__(self, images: np.ndarray, masks: np.ndarray):
        self.images, self.masks = images, masks

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        import torch

        return to_tensor(self.images[i])[0], torch.from_numpy(self.masks[i].astype(np.int64))
