"""Checks for the hand-labelled vegetation masks (labelling itself is manual).

Views are uploaded under their canonical SVI names, ``PANO__<pano_id>__h<heading>.png``.
Roboflow exports each view as ``PANO__<rf_id>__h<heading>_png.rf.<hash>.jpg`` plus
``..._mask.png`` (0 = background, 1 = vegetation), where ``rf_id`` is the pano id
with ``.`` -> ``_`` and runs of ``-`` collapsed (:func:`roboflow_id`; the 4 renamed
ids in the study all follow this rule).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from equitree.schemas.segmentation import LabelDatasetSummary, LabelSplitSummary

RF_NAME = re.compile(
    r"^PANO__(?P<rf_id>.+)__h(?P<heading>\d+)_png\.rf\.[0-9a-f]+(?P<mask>_mask)?\.(?:jpe?g|png)$"
)
SPLITS = ("train", "test")


def roboflow_id(pano_id: str) -> str:
    """The pano id as it appears in Roboflow export names."""
    return re.sub(r"-+", "-", pano_id.replace(".", "_"))


def index_export(root: Path) -> pd.DataFrame:
    """Image/mask pairs under ``root`` (any sub-folder: train/valid/test/...).

    Columns: ``rf_id, heading, image, mask, folder``. Unpaired files raise.
    """
    rows: dict[tuple[str, int, str], dict] = {}
    for f in root.rglob("PANO__*"):
        m = RF_NAME.match(f.name)
        if not m:
            continue
        key = (m["rf_id"], int(m["heading"]), f.parent.name)
        rec = rows.setdefault(
            key, {"rf_id": key[0], "heading": key[1], "folder": key[2], "image": None, "mask": None}
        )
        rec["mask" if m["mask"] else "image"] = f
    df = pd.DataFrame(list(rows.values()), columns=["rf_id", "heading", "folder", "image", "mask"])
    unpaired = df[df.image.isna() | df["mask"].isna()]
    if len(unpaired):
        raise ValueError(f"{len(unpaired)} views without image or mask, e.g. {unpaired.iloc[0].to_dict()}")
    return df.sort_values(["rf_id", "heading"]).reset_index(drop=True)


# ---- check ---------------------------------------------------------------------------------
def audit_labels(
    labels_dir: Path,
    label_split: pd.DataFrame,
    headings: Iterable[int],
    source: str,
    candidates: set[str] | None = None,
) -> LabelDatasetSummary:
    """Check the labels on disk against ``label_split`` (frozen-format columns)."""
    headings = tuple(int(h) for h in headings)
    problems: list[str] = []
    renamed = label_split[label_split.pano_id.map(roboflow_id) != label_split.pano_id_roboflow]
    if len(renamed):
        problems.append(
            f"{len(renamed)} pano_id_roboflow values break the rename rule: {renamed.pano_id.tolist()[:3]}"
        )
    ls = label_split.set_index("pano_id_roboflow")
    sizes: set[tuple[int, int]] = set()
    splits = []
    for split in SPLITS:
        idx = (
            index_export(labels_dir / split)
            if (labels_dir / split).exists()
            else pd.DataFrame(columns=["rf_id", "heading", "image", "mask"])
        )
        expected = ls[ls.ML_split == split]
        stray = sorted(set(idx.rf_id) - set(expected.index))
        if stray:
            where = [ls.ML_split.get(s, "nowhere") for s in stray]
            problems.append(f"{split}: {len(stray)} panoramas belong in {sorted(set(where))}: {stray[:3]}")
        have = idx.groupby("rf_id").heading.apply(lambda s: tuple(sorted(s))).to_dict()
        incomplete = [p for p in expected.index if have.get(p) != tuple(sorted(headings))]
        if incomplete:
            problems.append(
                f"{split}: {len(incomplete)} panoramas without all headings, e.g. {incomplete[:3]}"
            )
        veg = tot = 0
        for r in idx.itertuples():
            m = np.asarray(Image.open(r.mask))
            if not set(np.unique(m).tolist()) <= {0, 1}:
                problems.append(f"{r.mask.name}: mask values {np.unique(m).tolist()} not in {{0, 1}}")
            with Image.open(r.image) as im:
                if im.size != (m.shape[1], m.shape[0]):
                    problems.append(f"{r.image.name}: image {im.size} vs mask {m.shape[::-1]}")
                sizes.add(im.size)
            veg += int((m > 0).sum())
            tot += m.size
        on_disk = expected[expected.index.isin(set(idx.rf_id))]
        splits.append(
            LabelSplitSummary(
                split=split,
                n_panos=idx.rf_id.nunique(),
                n_views=len(idx),
                vegetation_share=veg / tot if tot else 0.0,
                strata={str(k): int(v) for k, v in on_disk.stratum.value_counts().sort_index().items()},
            )
        )
    if len(sizes) > 1:
        problems.append(f"mixed image sizes: {sorted(sizes)}")
    return LabelDatasetSummary(
        source=source,
        image_size=next(iter(sizes)) if len(sizes) == 1 else None,
        headings=headings,
        splits=splits,
        labelled_candidates=int(label_split.pano_id.isin(candidates).sum()) if candidates else None,
        problems=problems,
    )
