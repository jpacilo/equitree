"""Metro Manila scale-out: city boundaries (GADM 4.1) and 10 m analysis patches.

Work in progress (from the eq3 prototype, Apr 2026): the next phase moves from
H3 r9 cells in one city to 10 m x 10 m patches across the 16 cities of Metro
Manila. Not used by the Quezon City pipeline (scripts 01-16).
"""

from __future__ import annotations

import uuid
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely import MultiPolygon
from shapely import box as shapely_box

from equitree.config import CRS_WGS84

UTM_51N = "EPSG:32651"
GRID_SIZE_M = 10
_NS = uuid.UUID("6f1c2f4e-2a51-4d1e-9b0e-6571657472ee")  # namespace for stable patch ids

# GADM TYPE_2 "Lungsod|Siyudad" (city) in NCR, minus Pateros (137606, a municipality)
TYPE2_CITY = "Lungsod|Siyudad"
NAME1_NCR = "MetropolitanManila"
EXCLUDE_CC2 = ("137606",)


def load_metro_manila_cities(gadm_zip: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(f"zip://{gadm_zip}")
    m = (gdf.TYPE_2 == TYPE2_CITY) & (gdf.NAME_1 == NAME1_NCR) & (~gdf.CC_2.isin(EXCLUDE_CC2))
    return gdf.loc[m].reset_index(drop=True).to_crs(CRS_WGS84)


def build_patch_grid(city: gpd.GeoDataFrame, grid_m: int = GRID_SIZE_M) -> gpd.GeoDataFrame:
    """Square ``grid_m`` patches snapped to a UTM 51N lattice, clipped to the city.

    ``patch_id`` is a UUID5 of (city id, lower-left corner) -- stable across
    re-runs, unlike the prototype's random UUID4.
    """
    if len(city) != 1:
        raise ValueError("expected exactly one city row")
    row = city.iloc[0]
    city_utm = city[["geometry"]].to_crs(UTM_51N)
    minx, miny, maxx, maxy = city_utm.total_bounds
    minx, miny = np.floor([minx / grid_m, miny / grid_m]) * grid_m
    maxx, maxy = np.ceil([maxx / grid_m, maxy / grid_m]) * grid_m
    xx, yy = np.meshgrid(np.arange(minx, maxx, grid_m), np.arange(miny, maxy, grid_m))
    x, y = xx.ravel(), yy.ravel()
    grid = gpd.GeoDataFrame(
        {"x0": x, "y0": y}, geometry=shapely_box(x, y, x + grid_m, y + grid_m), crs=UTM_51N
    )

    patches = gpd.clip(grid, city_utm)
    patches = patches.loc[~patches.geometry.is_empty].copy()
    patches["patch_id"] = [
        str(uuid.uuid5(_NS, f"{row.CC_2}:{int(a)}:{int(b)}"))
        for a, b in zip(patches.x0, patches.y0, strict=True)
    ]
    patches["patch_area_sqm"] = patches.geometry.area
    patches["city_name"] = row.NAME_2
    patches["city_id"] = row.CC_2
    patches["geometry"] = [MultiPolygon([g]) if g.geom_type == "Polygon" else g for g in patches.geometry]
    cols = ["patch_id", "patch_area_sqm", "city_name", "city_id", "geometry"]
    return patches[cols].to_crs(CRS_WGS84).reset_index(drop=True)
