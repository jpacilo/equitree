"""Wealth-stratified selection of panoramas for labelling + train/test split.

Two stages, as in the study:

1. **Candidates** -- every panorama gets a stratum ``NTL-<quintile>__BUILT-<low|high>``
   from its H3 cell; ``label_frac`` of panoramas is drawn per stratum. These
   were labelled with SAM-assisted, human-in-the-loop masks in Roboflow.
2. **Split** -- the labelled panoramas are split 80/20 per stratum, grouped by
   panorama (all headings of a pano land in the same split; panos are >=100 m
   apart, so train and test views never share a location).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_strata(ntl_quintile: pd.Series, built_bin: pd.Series) -> pd.Series:
    return "NTL-" + ntl_quintile.astype(str) + "__BUILT-" + built_bin.astype(str)


def sample_candidates(panos: pd.DataFrame, label_frac: float, seed: int) -> pd.DataFrame:
    """Draw ``label_frac`` of panoramas per stratum. Input: [pano_id, stratum, ...]."""
    uniq = panos[["pano_id", "stratum"]].drop_duplicates()
    picked = uniq.groupby("stratum", group_keys=False)[["pano_id", "stratum"]].apply(
        lambda g: g.sample(frac=label_frac, random_state=seed)
    )
    return panos.assign(is_candidate=panos.pano_id.isin(set(picked.pano_id)))


def stratified_split(
    df: pd.DataFrame, test_frac: float, seed: int, stratum_col: str = "stratum"
) -> pd.Series:
    """Per-stratum test draw of round(n * test_frac), then a global nudge so the
    overall test share is exactly round(N * test_frac). One row per panorama."""
    rng = np.random.RandomState(seed)
    d = df.sample(frac=1.0, random_state=seed)
    split = pd.Series("train", index=d.index, name="ml_split")
    counts = d[stratum_col].value_counts().sort_index()
    targets = (counts * test_frac).round().astype(int)
    for s, n_test in targets.items():
        idx = d.index[d[stratum_col] == s].to_numpy().copy()
        rng.shuffle(idx)
        split.loc[idx[:n_test]] = "test"

    delta = int(round(len(d) * test_frac)) - int((split == "test").sum())
    if delta:
        per = pd.crosstab(d[stratum_col], split).reindex(columns=["train", "test"], fill_value=0)
        dev = (per["test"] - targets).abs().sort_values(ascending=False)
        for s in dev.index:
            if delta == 0:
                break
            src, dst = ("train", "test") if delta > 0 else ("test", "train")
            cand = d.index[(d[stratum_col] == s) & (split == src)]
            if len(cand):
                move = d.loc[cand].sample(n=1, random_state=seed).index
                split.loc[move] = dst
                delta += -1 if delta > 0 else 1
    return split.reindex(df.index)
