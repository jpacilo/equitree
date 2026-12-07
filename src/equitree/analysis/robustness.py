"""Checks on the RQ1 / RQ2 results that the published analysis did not report.

* the concentration index in its covariance form (identical to ``1 - 2 * AUC``)
* the Gini index of greenery itself (the ceiling on ``|CI|``)
* Erreygers' corrected index for a bounded variable
* bootstrap intervals for the CI, resampling cells or whole barangays
* the CI under other wealth rankings (each input of the index on its own)
* LISA cluster counts with a two-sided test and with Benjamini-Hochberg FDR
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from equitree.analysis.concentration import concentration_curve, concentration_index


def ci_covariance(h: np.ndarray, w: np.ndarray, rank: np.ndarray) -> float:
    """``CI = 2 cov_w(h, R) / mu`` with ``R`` the weighted fractional rank.

    ``R_i`` is the population share ranked below cell ``i`` plus half its own
    share. With these midpoint ranks the covariance form equals ``1 - 2 * AUC``
    of the trapezoid concentration curve exactly (Kakwani et al. 1997).
    """
    order = np.argsort(rank, kind="mergesort")
    h, w = np.asarray(h, float)[order], np.asarray(w, float)[order]
    w = w / w.sum()
    r = np.cumsum(w) - w / 2
    mu = float((w * h).sum())
    return float(2 * (w * (h - mu) * (r - (w * r).sum())).sum() / mu)


def gini(h: np.ndarray, w: np.ndarray) -> float:
    """Gini index of ``h`` across people: the CI with ``h`` ranked by itself."""
    return ci_covariance(h, w, h)


def erreygers(ci: float, mean: float, lo: float, hi: float) -> float:
    """Erreygers (2009) corrected index ``E = 4 mu / (hi - lo) * CI`` for ``h`` in ``[lo, hi]``."""
    return 4 * mean / (hi - lo) * ci


def city_ci(df: pd.DataFrame, metric: str, rank_col: str = "wealth_index") -> float:
    c = concentration_curve(df, rank_col=rank_col)
    return concentration_index(c.cum_pop_share, c[f"cum_exposure_{metric}_share"])


def bootstrap_ci(
    df: pd.DataFrame, metrics=("ndvi", "gvi"), n: int = 2000, seed: int = 0, cluster: str | None = None
) -> dict[str, dict]:
    """Percentile bootstrap of the city CI.

    ``cluster=None`` resamples cells. ``cluster="barangay_code"`` resamples whole
    barangays, which keeps neighbouring cells together and so allows for
    spatial dependence within a barangay. Wealth ranks are re-derived in each
    draw from the fixed wealth index (the PCA is not re-fitted).
    """
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(n) for m in metrics}
    if cluster is None:
        for b in range(n):
            s = df.iloc[rng.integers(0, len(df), len(df))]
            for m in metrics:
                draws[m][b] = ci_covariance(s[f"{m}_mean"], s.pop_sum, s.wealth_index)
    else:
        groups = [g for _, g in df.groupby(cluster)]
        for b in range(n):
            s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for m in metrics:
                draws[m][b] = ci_covariance(s[f"{m}_mean"], s.pop_sum, s.wealth_index)
    out = {}
    for m in metrics:
        lo, hi = np.percentile(draws[m], [2.5, 97.5])
        out[m] = {"lo": float(lo), "hi": float(hi), "se": float(draws[m].std(ddof=1)), "share_negative": float((draws[m] < 0).mean())}
    return out


def rank_sensitivity(df: pd.DataFrame, metrics=("ndvi", "gvi")) -> list[dict]:
    """City CI when cells are ranked by each wealth input alone."""
    rows = []
    for col, label in (
        ("wealth_index", "Wealth index (both inputs)"),
        ("ntl_log", "Night-time lights only"),
        ("building_density", "Building density only"),
    ):
        rows.append({"rank_by": col, "label": label, **{m: city_ci(df, m, col) for m in metrics}})
    return rows


def bh_reject(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: which hypotheses are rejected at FDR ``q``."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    passed = p[order] <= q * np.arange(1, n + 1) / n
    k = np.nonzero(passed)[0].max() + 1 if passed.any() else 0
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def lisa_pvalues(
    cells: pd.DataFrame, w, metrics=("ndvi", "gvi"), permutations: int = 999, seed: int = 42
) -> dict[str, dict[str, np.ndarray]]:
    """Re-run the published bivariate local Moran's I and return its pseudo
    p-values under each alternative esda offers.

    Replays script 16's RNG use (seed once, then NDVI before GVI; its global
    statistic runs on a private RNG state) so the permutations are the
    published ones. The published run used esda's default, ``"directed"``: the
    tail is picked after seeing the observed value, so the p-value is half the
    two-sided one (esda's docs: "not advised ... included solely to reproduce
    past results").
    """
    from esda.moran import Moran_Local_BV
    from esda.significance import calculate_significance

    x = cells["wealth_index"].to_numpy(float)
    np.random.seed(seed)
    out = {}
    for m in metrics:
        lisa = Moran_Local_BV(x, cells[f"{m}_mean_z"].to_numpy(float), w, permutations=permutations, keep_simulations=True)
        out[m] = {
            "Is": lisa.Is,
            "q": lisa.q,
            "directed": lisa.p_sim,
            "two-sided": calculate_significance(lisa.Is, lisa.rlisas, alternative="two-sided"),
        }
    return out
