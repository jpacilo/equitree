"""Assemble the analysis-ready H3 table (one row per study cell)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from equitree.analysis.wealth import add_wealth_index, zscore
from equitree.config import AnalysisConfig, Paths
from equitree.schemas.analysis import WealthIndexSummary


def gvi_per_cell(gvi_panos: pd.DataFrame, pano_h3: pd.DataFrame) -> pd.DataFrame:
    """Mean / median / count of panorama GVI per H3 cell."""
    j = pano_h3[["pano_id", "h3_uid"]].merge(gvi_panos[["pano_id", "gvi_mean"]], on="pano_id", how="inner")
    g = j.groupby("h3_uid")["gvi_mean"].agg(["mean", "median", "count"]).reset_index()
    g.columns = ["h3_uid", "gvi_mean", "gvi_median", "gvi_count"]
    return g


def build_analysis_cells(p: Paths, cfg: AnalysisConfig) -> tuple[gpd.GeoDataFrame, WealthIndexSummary, dict]:
    """Study grid x population x NTL x building density x NDVI x GVI, filtered.

    Filters: ``pop_sum > min_population`` and ``gvi_count >= min_gvi_panos``.
    Returns the frame (with wealth index + greenery z-scores), the wealth
    summary and a dict of row counts after each join (for the methods text).
    """
    cells = gpd.read_parquet(p.h3_cells)
    pop = pd.read_parquet(p.h3_population)
    ntl = pd.read_parquet(p.h3_nightlights)
    bld = pd.read_parquet(p.h3_buildings)
    ndvi = pd.read_parquet(p.h3_ndvi)
    gvi = gvi_per_cell(pd.read_parquet(p.gvi_panos), pd.read_parquet(p.pano_h3))

    counts = {"study_grid": len(cells)}
    df = cells.merge(pop.loc[pop.pop_sum > cfg.min_population, ["h3_uid", "pop_sum"]], on="h3_uid")
    counts["populated"] = len(df)
    df = (
        df.merge(ntl[["h3_uid", "ntl_log"]], on="h3_uid")
        .merge(bld[["h3_uid", "building_density"]], on="h3_uid")
        .merge(ndvi[["h3_uid", "ndvi_mean", "ndvi_median"]], on="h3_uid")
    )
    counts["with_gvi_any"] = int(df.h3_uid.isin(gvi.h3_uid).sum())
    df = df.merge(gvi.loc[gvi.gvi_count >= cfg.min_gvi_panos], on="h3_uid")
    counts["analysis"] = len(df)
    if df.isna().any().any():
        raise ValueError(f"missing values after join: {df.isna().sum()[lambda s: s > 0].to_dict()}")

    df, wealth = add_wealth_index(df, cfg.pca_random_state)
    for m in ("ndvi", "gvi"):
        df[f"{m}_mean_z"] = zscore(df[f"{m}_mean"])
    return gpd.GeoDataFrame(df, geometry="geometry", crs=cells.crs), wealth, counts
