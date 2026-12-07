"""Batch GVI inference over the SVI archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from equitree.schemas.svi import image_filename
from equitree.segmentation.data import to_tensor


class _SVIFiles(Dataset):
    def __init__(self, views: pd.DataFrame, img_dir: Path, size: int):
        self.rows = views[["pano_id", "heading"]].to_records(index=False)
        self.dir, self.size = img_dir, size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        pano, h = self.rows[i]
        img = Image.open(self.dir / image_filename(pano, int(h))).convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        return to_tensor(np.asarray(img))[0], i


@torch.no_grad()
def predict_views(
    model: torch.nn.Module, views: pd.DataFrame, img_dir: Path, size: int = 640, batch_size: int = 16
) -> pd.DataFrame:
    """Per-view GVI: share of pixels whose argmax class is vegetation (1).

    ``mean_veg_confidence`` = mean softmax max-probability over vegetation pixels.
    """
    dev = next(model.parameters()).device
    loader = DataLoader(_SVIFiles(views, img_dir, size), batch_size=batch_size, shuffle=False)
    veg = np.zeros(len(views), np.int64)
    tot = np.zeros(len(views), np.int64)
    conf = np.zeros(len(views), np.float64)
    for x, idx in tqdm(loader, desc="GVI inference", unit="batch"):
        probs = torch.softmax(model(x.to(dev))["out"], dim=1)
        c, pred = probs.max(dim=1)
        is_veg = pred == 1
        n_veg = is_veg.flatten(1).sum(1)
        conf_sum = (c * is_veg).flatten(1).sum(1)
        idx = idx.numpy()
        veg[idx] = n_veg.cpu().numpy()
        tot[idx] = pred[0].numel()
        conf[idx] = torch.where(n_veg > 0, conf_sum / n_veg.clamp(min=1), 0.0).cpu().numpy()
    out = views.copy()
    out["veg_pixels"], out["total_pixels"] = veg, tot
    out["gvi"] = veg / tot
    out["mean_veg_confidence"] = conf
    return out


def aggregate_panos(view_preds: pd.DataFrame) -> pd.DataFrame:
    """Pixel-pooled GVI per (site, panorama) over all headings + per-heading GVI."""
    keys = ["svi_uid", "pano_id"]
    agg = (
        view_preds.groupby(keys)
        .agg(
            veg_pixels=("veg_pixels", "sum"),
            total_pixels=("total_pixels", "sum"),
            mean_confidence=("mean_veg_confidence", "mean"),
            n_views=("heading", "size"),
            capture_date=("capture_date", "first"),
            pano_lat=("pano_lat", "first"),
            pano_lng=("pano_lng", "first"),
        )
        .reset_index()
    )
    agg["gvi_mean"] = agg.veg_pixels / agg.total_pixels
    per = (
        view_preds.pivot_table(index=keys, columns="heading", values="gvi")
        .add_prefix("gvi_view_")
        .reset_index()
    )
    return agg.merge(per, on=keys, how="left")
