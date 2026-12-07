"""Classical baselines: Otsu thresholding (no learning) and a pixel-wise linear SVM."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from equitree.segmentation.metrics import ConfusionMatrix


def evaluate_predictor(predict, images: np.ndarray, masks: np.ndarray):
    cm = ConfusionMatrix(2)
    for img, m in zip(images, masks, strict=True):
        cm.update(predict(img), m)
    return cm.compute()


@dataclass
class OtsuSegmentor:
    """Otsu threshold on HSV saturation, blurred, with morphological clean-up."""

    channel_index: int = 1  # HSV: 0 hue, 1 saturation, 2 value
    blur_kernel: int = 5
    morph_kernel: int = 5
    morph_iterations: int = 2

    def predict(self, image: np.ndarray) -> np.ndarray:
        ch = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, self.channel_index]
        ch = cv2.GaussianBlur(ch, (self.blur_kernel, self.blur_kernel), 0)
        _, mask = cv2.threshold(ch, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=self.morph_iterations)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=self.morph_iterations)

    def config(self) -> dict:
        return {"color_space": "HSV", **self.__dict__}


def pixel_features(image: np.ndarray) -> np.ndarray:
    """``(H, W, 7)``: R, G, B, H, S, V (all in [0, 1]) and ExG = 2G - R - B."""
    rgb = image.astype(np.float64) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float64)
    h, s, v = hsv[..., 0] / 180.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    exg = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    return np.dstack([rgb, h, s, v, exg])


@dataclass
class LinearSVMSegmentor:
    C: float = 1.0
    max_iter: int = 1000
    pixel_budget: int = 200_000
    class_balance: float = 0.5
    seed: int = 42
    scaler: StandardScaler = field(default_factory=StandardScaler, repr=False)
    clf: LinearSVC | None = field(default=None, repr=False)

    def _sample(self, images: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Class-balanced pixel sample, filled greedily image by image.

        Seed algorithm, kept for reproducibility: each class takes as many
        pixels as it still needs from the current image, so the budget is in
        practice filled by the first few training images. A per-image cap
        would give a more representative sample; changing it changes the
        reported baseline numbers.
        """
        per_class = int(self.pixel_budget * self.class_balance)
        np.random.seed(self.seed)
        feats: dict[int, list] = {0: [], 1: []}
        counts = {0: 0, 1: 0}
        for img, m in zip(images, masks, strict=True):
            if min(counts.values()) >= per_class:
                break
            f = pixel_features(img).reshape(-1, 7)
            lab = m.ravel()
            for c in (0, 1):
                need = per_class - counts[c]
                idx = np.flatnonzero(lab == c)
                if need <= 0 or idx.size == 0:
                    continue
                take = np.random.choice(idx, min(need, idx.size), replace=False)
                feats[c].append(f[take])
                counts[c] += take.size
        x = np.vstack(feats[0] + feats[1])
        y = np.concatenate([np.zeros(counts[0], np.uint8), np.ones(counts[1], np.uint8)])
        perm = np.random.permutation(len(y))
        return x[perm], y[perm]

    def fit(self, images: np.ndarray, masks: np.ndarray) -> LinearSVMSegmentor:
        x, y = self._sample(images, masks)
        x = self.scaler.fit_transform(x)
        self.clf = LinearSVC(
            C=self.C, max_iter=self.max_iter, dual=False, loss="squared_hinge", random_state=self.seed
        )
        self.clf.fit(x, y)
        self.n_train_pixels = int(len(y))
        return self

    def predict(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        f = self.scaler.transform(pixel_features(image).reshape(-1, 7))
        return self.clf.predict(f).reshape(h, w).astype(np.uint8)

    def config(self) -> dict:
        return {
            "features": ["R", "G", "B", "H", "S", "V", "ExG"],
            "C": self.C,
            "max_iter": self.max_iter,
            "dual": False,
            "loss": "squared_hinge",
            "pixel_budget": self.pixel_budget,
            "class_balance": self.class_balance,
            "seed": self.seed,
        }
