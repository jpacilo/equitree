"""Confusion-matrix segmentation metrics (macro over classes).

Same definitions as the seed notebooks, vectorised with ``np.bincount`` (the
seed looped over every pixel in Python).
"""

from __future__ import annotations

import numpy as np

from equitree.schemas.segmentation import SegmentationMetrics


class ConfusionMatrix:
    def __init__(self, num_classes: int = 2, ignore_index: int = 255):
        self.k = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.cm = np.zeros((self.k, self.k), dtype=np.int64)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        """``preds`` / ``targets``: integer class maps of identical shape."""
        p = np.asarray(preds).ravel().astype(np.int64)
        t = np.asarray(targets).ravel().astype(np.int64)
        keep = (t != self.ignore_index) & (t >= 0) & (t < self.k) & (p >= 0) & (p < self.k)
        self.cm += np.bincount(t[keep] * self.k + p[keep], minlength=self.k**2).reshape(self.k, self.k)

    def compute(self, loss: float | None = None) -> SegmentationMetrics:
        cm = self.cm.astype(float)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp

        def div(a, b):
            return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

        iou = div(tp, tp + fp + fn)
        dice = div(2 * tp, 2 * tp + fp + fn)
        prec = div(tp, tp + fp)
        rec = div(tp, tp + fn)
        return SegmentationMetrics(
            miou=float(iou.mean()),
            dice=float(dice.mean()),
            precision=float(prec.mean()),
            recall=float(rec.mean()),
            iou_per_class=iou.tolist(),
            dice_per_class=dice.tolist(),
            loss=loss,
        )
