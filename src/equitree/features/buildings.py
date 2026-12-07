"""Google Open Buildings v3 -> per-cell building stats."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from equitree.config import CRS_METRIC, CRS_WGS84

_BBOX_PAD_DEG = 0.01  # ~1 km; footprints are tiny, this only guards the bbox prefilter


def load_buildings(csv_gz: Path, area: gpd.GeoDataFrame, chunksize: int = 1_000_000) -> gpd.GeoDataFrame:
    """Footprints intersecting ``area`` (all confidences; filter downstream).

    The national tile is 1.3 GB, so rows are prefiltered on their centroid
    lat/lng against the padded AOI bbox before any WKT is parsed.
    """
    area = area.to_crs(CRS_WGS84)
    minx, miny, maxx, maxy = area.total_bounds
    minx, miny, maxx, maxy = (
        minx - _BBOX_PAD_DEG,
        miny - _BBOX_PAD_DEG,
        maxx + _BBOX_PAD_DEG,
        maxy + _BBOX_PAD_DEG,
    )
    parts = []
    for chunk in pd.read_csv(csv_gz, compression="gzip", chunksize=chunksize):
        m = chunk.longitude.between(minx, maxx) & chunk.latitude.between(miny, maxy)
        if m.any():
            parts.append(chunk.loc[m])
    df = pd.concat(parts, ignore_index=True)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkt(df["geometry"]), crs=CRS_WGS84)
    gdf = gdf.sjoin(area[["geometry"]], how="inner").drop(columns="index_right")
    return gdf.reset_index(drop=True)


def aggregate_to_cells(
    buildings: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, min_confidence: float = 0.0
) -> pd.DataFrame:
    """Count / footprint area / density (% of cell area) per cell.

    A footprint that straddles cells is counted (with its full area) in each
    cell it intersects -- the seed's convention, kept for reproducibility.
    Areas are in EPSG:3857 for both footprints and cells so the ratio is
    unaffected by the projection's scale factor.
    """
    b = buildings.loc[buildings.confidence >= min_confidence, ["full_plus_code", "geometry"]]
    b = b.to_crs(CRS_METRIC)
    c = cells[["h3_uid", "geometry"]].to_crs(CRS_METRIC)
    j = gpd.sjoin(b, c, how="left", predicate="intersects")
    j["area"] = j.geometry.area
    agg = (
        j.groupby("h3_uid")
        .agg(
            building_count=("full_plus_code", "count"),
            building_total_area=("area", "sum"),
            building_mean_area=("area", "mean"),
        )
        .reset_index()
    )
    out = c.merge(agg, on="h3_uid", how="left")
    for col in ("building_count", "building_total_area", "building_mean_area"):
        out[col] = out[col].fillna(0)
    out["building_count"] = out["building_count"].astype(int)
    out["building_density"] = 100 * out["building_total_area"] / out.geometry.area
    cols = ["h3_uid", "building_count", "building_total_area", "building_mean_area", "building_density"]
    return pd.DataFrame(out[cols])


def built_bin(h3_buildings: pd.DataFrame) -> pd.Series:
    """'high'/'low' built-up bin: median split of density among cells with buildings."""
    count = h3_buildings["building_count"].fillna(0)
    has = count > 0
    median = h3_buildings.loc[has, "building_density"].median() if has.any() else 0.0
    high = has & (h3_buildings["building_density"] >= median)
    return pd.Series(np.where(high, "high", "low"), index=h3_buildings.index, name="built_bin")
