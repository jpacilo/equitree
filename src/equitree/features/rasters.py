"""Raster layers aggregated to H3: nightlights, NDVI, population."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from equitree.geo.raster import zonal

WORLDPOP_NODATA = -99999


def nightlights_to_cells(cells: gpd.GeoDataFrame, tif: Path) -> pd.DataFrame:
    """VIIRS radiance (nW/cm2/sr) per cell.

    ntl_mean      mean radiance of touching pixels
    n_valid_px    pixel count (QC: low = edge / coastal cells)
    ntl_log       log1p(ntl_mean) -- tames bright CBD tails; the wealth-index input
    ntl_norm_0_1  min-max of ntl_log within the city
    ntl_decile    1 (darkest) .. 10 (brightest)
    """
    zs = zonal(cells, tif, stats=["mean", "count"])
    df = pd.DataFrame(
        {
            "h3_uid": cells["h3_uid"].astype(str).to_numpy(),
            "ntl_mean": [z["mean"] for z in zs],
            "n_valid_px": [z["count"] for z in zs],
        }
    )
    df["ntl_mean"] = df["ntl_mean"].astype(float)
    df["ntl_log"] = np.log1p(df["ntl_mean"].clip(lower=0))
    lo, hi = df["ntl_log"].min(), df["ntl_log"].max()
    df["ntl_norm_0_1"] = (df["ntl_log"] - lo) / (hi - lo) if hi > lo else 0.0
    df["ntl_decile"] = pd.qcut(df["ntl_norm_0_1"], 10, labels=False, duplicates="drop") + 1
    return df


def ntl_quintile(ntl: pd.DataFrame) -> pd.Series:
    """NTL quintile (1..5) used to stratify the labelling sample.

    Ranked on ``ntl_log`` among cells with valid pixels, winsorised at p99.
    """
    valid = ntl["n_valid_px"].fillna(0).gt(0) & ntl["ntl_log"].notna()
    vals = ntl.loc[valid, "ntl_log"]
    vals = np.minimum(vals, vals.quantile(0.99))
    q = pd.Series(pd.NA, index=ntl.index, dtype="Int64", name="ntl_quintile")
    q.loc[valid] = pd.qcut(vals, q=5, labels=[1, 2, 3, 4, 5]).astype("Int64")
    return q


def ndvi_to_cells(cells: gpd.GeoDataFrame, tif: Path, vegetation_threshold: float) -> pd.DataFrame:
    """Sentinel-2 NDVI per cell (mean, median, pixel count, canopy flag share)."""
    zs = zonal(cells, tif, stats=["mean", "median", "count"])
    df = pd.DataFrame(
        {
            "h3_uid": cells["h3_uid"].astype(str).to_numpy(),
            "ndvi_mean": [z["mean"] for z in zs],
            "ndvi_median": [z["median"] for z in zs],
            "valid_px": [z["count"] for z in zs],
        }
    )
    green = [z["count"] if (z["mean"] is not None and z["mean"] >= vegetation_threshold) else 0 for z in zs]
    df["green_px"] = green
    df["canopy_frac"] = df["green_px"] / df["valid_px"].replace(0, np.nan)
    return df


def population_to_cells(cells: gpd.GeoDataFrame, tif: Path) -> pd.DataFrame:
    """WorldPop 2020 (100 m, UN-adjusted) people per cell.

    Not ``all_touched``: a pixel counts toward the cell containing its centre,
    so population is not double-counted across neighbouring cells.
    """
    zs = zonal(cells, tif, stats=["sum", "mean", "count"], all_touched=False, nodata=WORLDPOP_NODATA)
    return pd.DataFrame(
        {
            "h3_uid": cells["h3_uid"].astype(str).to_numpy(),
            "pop_sum": [z["sum"] for z in zs],
            "pop_mean": [z["mean"] for z in zs],
        }
    )
