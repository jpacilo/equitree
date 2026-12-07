"""H3 helpers: the spatial backbone (resolution 9 by default).

Uses the ``h3`` v4 API directly (the seed used the unmaintained ``h3pandas``).
"""

from __future__ import annotations

from collections.abc import Iterable

import geopandas as gpd
import h3
import pandas as pd
from libpysal import weights
from shapely.geometry import Polygon, mapping

from equitree.config import CRS_WGS84


def cell_polygon(cell: str) -> Polygon:
    return Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])


def cells_to_gdf(cells: Iterable[str], col: str = "h3_uid") -> gpd.GeoDataFrame:
    cells = list(cells)
    return gpd.GeoDataFrame({col: cells}, geometry=[cell_polygon(c) for c in cells], crs=CRS_WGS84)


def polyfill(area: gpd.GeoDataFrame, resolution: int) -> gpd.GeoDataFrame:
    """All cells whose centroid falls inside ``area`` (h3 centroid containment)."""
    area = area.to_crs(CRS_WGS84)
    cells: set[str] = set()
    for geom in area.geometry:
        cells |= set(h3.geo_to_cells(mapping(geom), resolution))
    return cells_to_gdf(sorted(cells))


def neighbors(cell: str, k: int = 1) -> set[str]:
    return set(h3.grid_disk(cell, k)) - {cell}


def drop_isolates(cells: Iterable[str], k: int = 1) -> list[str]:
    """Keep cells with at least one k-ring neighbour inside the set."""
    s = set(cells)
    return [c for c in cells if neighbors(c, k) & s]


def h3_weights(cells: Iterable[str], k: int = 1) -> tuple[list[str], weights.W, int]:
    """Row-standardised k-ring adjacency weights over ``cells``.

    Returns ``(ordered_cells, W, n_isolates)``. Cells are sorted for a stable
    order and isolates (no neighbour in the set) are dropped, matching the seed.
    """
    ordered = sorted(set(cells))
    kept = drop_isolates(ordered, k)
    idx = {c: i for i, c in enumerate(kept)}
    neigh = {i: [idx[n] for n in neighbors(c, k) if n in idx] for i, c in enumerate(kept)}
    w = weights.W(neigh, silence_warnings=True)
    w.transform = "r"
    return kept, w, len(ordered) - len(kept)


def points_to_cells(points: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> pd.DataFrame:
    """Spatial join points -> containing H3 cell (inner)."""
    j = points.to_crs(CRS_WGS84).sjoin(cells[["h3_uid", "geometry"]], how="inner")
    return pd.DataFrame(j.drop(columns=["index_right", "geometry"]))
