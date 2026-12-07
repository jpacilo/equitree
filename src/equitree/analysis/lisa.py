"""RQ2 - bivariate local Moran's I (wealth vs neighbours' greenery)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from esda.moran import Moran_BV, Moran_Local_BV

from equitree.geo.h3grid import h3_weights
from equitree.schemas.analysis import CLUSTER_ORDER, LISAClusterSummary, LISAResult

QUADRANT = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}


def prepare(df: pd.DataFrame, k: int = 1):
    """Sort cells, drop spatial isolates and build row-standardised H3 weights."""
    kept, w, n_iso = h3_weights(df["h3_uid"], k)
    d = df.set_index("h3_uid").loc[kept].reset_index()
    return d, w, n_iso


def bivariate_lisa(
    df: pd.DataFrame,
    w,
    metric: str,
    n_isolates: int,
    x_col: str = "wealth_index",
    alpha: float = 0.05,
    permutations: int = 999,
    seed: int = 42,
) -> tuple[pd.DataFrame, LISAResult]:
    """Classify cells into HH / HL / LH / LL (p_sim < alpha) or N/S.

    Quadrants: x = own wealth, y = spatial lag of greenery (z-scored).
    The permutation RNG must be seeded by the caller (``np.random.seed``) *once*
    before running NDVI then GVI, to reproduce the published draws.
    """
    x = df[x_col].to_numpy(float)
    y = df[f"{metric}_mean_z"].to_numpy(float)
    lisa = Moran_Local_BV(x, y, w, permutations=permutations)
    sig = lisa.p_sim < alpha
    cluster = np.where(sig, pd.Series(lisa.q).map(QUADRANT).to_numpy(), "N/S")

    out = df[["h3_uid", "pop_sum"]].copy()
    out[f"cluster_{metric}"] = cluster
    out[f"{metric}_I"] = lisa.Is
    out[f"{metric}_p"] = lisa.p_sim
    out[f"{metric}_q"] = lisa.q

    tot = out.pop_sum.sum()
    clusters = []
    for c in CLUSTER_ORDER:
        m = out[f"cluster_{metric}"] == c
        clusters.append(
            LISAClusterSummary(
                cluster=c,
                n_cells=int(m.sum()),
                pop_sum=float(out.pop_sum[m].sum()),
                pop_share=float(out.pop_sum[m].sum() / tot),
            )
        )
    # global statistic on a private RNG state so it does not shift the local draws
    state = np.random.get_state()
    np.random.seed(seed)
    glob = Moran_BV(x, y, w, permutations=permutations)
    np.random.set_state(state)
    res = LISAResult(
        metric=metric,
        x=x_col,
        alpha=alpha,
        permutations=permutations,
        seed=seed,
        n_cells=len(df),
        n_isolates=n_isolates,
        mean_neighbors=float(w.mean_neighbors),
        mean_local_i=float(np.mean(lisa.Is)),
        moran_bv_i=float(glob.I),
        moran_bv_p_sim=float(glob.p_sim),
        clusters=clusters,
    )
    return out, res
