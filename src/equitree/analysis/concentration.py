"""RQ1 - concentration curves and the concentration index (CI).

Cells are ranked poor -> rich by the wealth index; exposure is greenery x
population. ``CI = 1 - 2 * AUC`` of the concentration curve:

* ``CI < 0``  pro-poor (curve above the diagonal; poorer people get more greenery)
* ``CI = 0``  equal
* ``CI > 0``  pro-rich
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from equitree.schemas.analysis import ConcentrationResult, ExposureShares, QuintileGreenery

METRICS = ("ndvi", "gvi")
QUINTILE_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def concentration_curve(
    df: pd.DataFrame, rank_col: str = "wealth_index", pop_col: str = "pop_sum"
) -> pd.DataFrame:
    """Sort by wealth and add cumulative population / exposure shares."""
    d = df.sort_values(rank_col, kind="mergesort").reset_index(drop=True).copy()
    d["cum_pop_share"] = d[pop_col].cumsum() / d[pop_col].sum()
    for m in METRICS:
        d[f"exposure_{m}"] = d[f"{m}_mean"] * d[pop_col]
        d[f"cum_exposure_{m}_share"] = d[f"exposure_{m}"].cumsum() / d[f"exposure_{m}"].sum()
    return d


def concentration_index(cum_pop: np.ndarray, cum_exposure: np.ndarray) -> float:
    """``1 - 2 * AUC``, with the (0, 0) origin prepended."""
    x = np.insert(np.asarray(cum_pop, float), 0, 0.0)
    y = np.insert(np.asarray(cum_exposure, float), 0, 0.0)
    return 1.0 - 2.0 * _trapz(y, x)


def interpolate_curve(curve: pd.DataFrame, metric: str, breaks=QUINTILE_EDGES) -> np.ndarray:
    x = np.insert(curve["cum_pop_share"].to_numpy(), 0, 0.0)
    y = np.insert(curve[f"cum_exposure_{metric}_share"].to_numpy(), 0, 0.0)
    return np.interp(np.asarray(breaks), x, y)


def population_quintile_values(curve: pd.DataFrame, metric: str, edges=QUINTILE_EDGES) -> list[np.ndarray]:
    """Raw greenery values of cells falling in each 20% *population* bin (boxplots)."""
    s = curve["cum_pop_share"]
    return [
        curve.loc[(s > lo) & (s <= hi), f"{metric}_mean"].to_numpy()
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]


def ci_result(df: pd.DataFrame, scope: str, code: str, name: str) -> ConcentrationResult:
    c = concentration_curve(df)
    return ConcentrationResult(
        scope=scope,
        code=code,
        name=name,
        n_cells=len(df),
        population=float(df["pop_sum"].sum()),
        ci_ndvi=concentration_index(c.cum_pop_share, c.cum_exposure_ndvi_share),
        ci_gvi=concentration_index(c.cum_pop_share, c.cum_exposure_gvi_share),
        median_ndvi=float(df["ndvi_mean"].median()),
        median_gvi=float(df["gvi_mean"].median()),
    )


def exposure_shares(df: pd.DataFrame, metric: str) -> ExposureShares:
    c = concentration_curve(df)
    e = c[f"exposure_{metric}"]
    tot = e.sum()
    s = c["cum_pop_share"]
    return ExposureShares(
        poorest_20=float(e[s <= 0.2].sum() / tot),
        poorest_40=float(e[s <= 0.4].sum() / tot),
        richest_20=float(e[s > 0.8].sum() / tot),
        richest_10=float(e[s > 0.9].sum() / tot),
    )


def quintile_table(df: pd.DataFrame) -> list[QuintileGreenery]:
    out = []
    for q, g in df.groupby("wealth_quintile"):
        pop = g["pop_sum"].sum()
        out.append(
            QuintileGreenery(
                quintile=int(q),
                n_cells=len(g),
                population=float(pop),
                ndvi_mean=float(g["ndvi_mean"].mean()),
                gvi_mean=float(g["gvi_mean"].mean()),
                ndvi_popw_mean=float((g["ndvi_mean"] * g["pop_sum"]).sum() / pop),
                gvi_popw_mean=float((g["gvi_mean"] * g["pop_sum"]).sum() / pop),
            )
        )
    return out


def barangay_cis(
    cells: pd.DataFrame, membership: pd.DataFrame, grid_cell_counts: pd.Series, min_cells: int
) -> list[ConcentrationResult]:
    """CI per barangay, for barangays covering >= ``min_cells`` study-grid cells.

    ``grid_cell_counts``: cells per barangay_code on the *study grid* (the
    eligibility rule of the study); the CI itself uses the analysis cells in it.
    Wealth ranks stay city-wide, so a barangay CI says how greenery is shared
    between its relatively poorer and richer parts.
    """
    eligible = grid_cell_counts[grid_cell_counts >= min_cells]
    names = membership.drop_duplicates("barangay_code").set_index("barangay_code")["barangay_name"]
    out = []
    for code in eligible.sort_values(ascending=False, kind="mergesort").index:
        sub = cells.loc[cells.h3_uid.isin(membership.loc[membership.barangay_code == code, "h3_uid"])]
        if len(sub) < 2:
            continue
        out.append(ci_result(sub, "barangay", code, names[code]))
    return out
