"""Wealth-intensity proxy: PC1 of z-scored nighttime lights and building density.

This is an *urban-advantage* index (economic activity x built intensity), not
household income -- see docs/methodology.md for the caveats.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from equitree.schemas.analysis import WealthIndexSummary

WEALTH_INPUTS = ("ntl_log", "building_density")


def zscore(s: pd.Series) -> np.ndarray:
    """Population z-score (ddof=0), as scipy.stats.zscore."""
    return stats.zscore(s.to_numpy(dtype=float))


def add_wealth_index(df: pd.DataFrame, random_state: int = 0) -> tuple[pd.DataFrame, WealthIndexSummary]:
    df = df.copy()
    zcols = []
    for c in WEALTH_INPUTS:
        df[f"{c}_z"] = zscore(df[c])
        zcols.append(f"{c}_z")
    x = df[zcols].to_numpy()
    pca = PCA(n_components=2, random_state=random_state).fit(x)
    pc1 = pca.transform(x)[:, 0]
    # orient PC1 so that higher = wealthier (sign of an eigenvector is arbitrary)
    if np.corrcoef(pc1, df["ntl_log"])[0, 1] < 0:
        pc1, comps = -pc1, -pca.components_[0]
    else:
        comps = pca.components_[0]
    df["wealth_index"] = pc1
    df["wealth_rank"] = df["wealth_index"].rank(pct=True)
    df["wealth_decile"] = pd.qcut(df["wealth_index"], 10, labels=False) + 1
    df["wealth_quintile"] = pd.qcut(df["wealth_index"], 5, labels=False) + 1

    summary = WealthIndexSummary(
        inputs=list(WEALTH_INPUTS),
        n_cells=len(df),
        explained_variance_ratio=pca.explained_variance_ratio_.round(6).tolist(),
        pc1_loadings=dict(zip(WEALTH_INPUTS, comps.round(6).tolist(), strict=True)),
        corr_with_inputs={c: float(np.corrcoef(pc1, df[c])[0, 1]) for c in WEALTH_INPUTS},
        min=float(pc1.min()),
        max=float(pc1.max()),
        quintile_edges=np.quantile(pc1, [0.2, 0.4, 0.6, 0.8]).tolist(),
    )
    return df, summary
