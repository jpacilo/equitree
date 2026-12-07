"""Administrative boundaries (PSA/NAMRIA via HDX COD-AB, 2023-11-06)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from equitree.config import CRS_WGS84


def load_city(adm3_shp: Path, city_code: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(adm3_shp, columns=["ADM3_EN", "ADM3_PCODE"])
    gdf = gdf.loc[city_code == gdf.ADM3_PCODE].reset_index(drop=True).to_crs(CRS_WGS84)
    if gdf.empty:
        raise ValueError(f"city {city_code} not found in {adm3_shp.name}")
    return gdf


def load_barangays(adm4_shp: Path, city_code: str) -> gpd.GeoDataFrame:
    cols = ["ADM4_EN", "ADM4_PCODE", "ADM3_EN", "ADM3_PCODE"]
    gdf = gpd.read_file(adm4_shp, columns=cols)
    return gdf.loc[city_code == gdf.ADM3_PCODE].reset_index(drop=True).to_crs(CRS_WGS84)


def barangay_membership(barangays: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> pd.DataFrame:
    """Many-to-many cell <-> barangay table (a cell belongs to every barangay it
    intersects). This is the membership used for the barangay-level CIs."""
    j = barangays[["ADM4_PCODE", "ADM4_EN", "geometry"]].sjoin(cells[["h3_uid", "geometry"]], how="inner")
    out = pd.DataFrame(j[["h3_uid", "ADM4_PCODE", "ADM4_EN"]])
    return out.rename(columns={"ADM4_PCODE": "barangay_code", "ADM4_EN": "barangay_name"})


def primary_barangay(barangays: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> pd.DataFrame:
    """One barangay per cell (the one containing the cell centroid), for display."""
    cent = cells[["h3_uid"]].copy()
    cent = gpd.GeoDataFrame(cent, geometry=cells.geometry.representative_point(), crs=cells.crs)
    j = cent.sjoin(barangays[["ADM4_PCODE", "ADM4_EN", "geometry"]], how="left")
    j = j.drop_duplicates("h3_uid")
    out = pd.DataFrame(j[["h3_uid", "ADM4_PCODE", "ADM4_EN"]])
    return out.rename(columns={"ADM4_PCODE": "barangay_code", "ADM4_EN": "barangay_name"})
