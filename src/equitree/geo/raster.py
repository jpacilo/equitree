"""Raster -> H3 zonal statistics."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import rasterio
from rasterstats import zonal_stats


def zonal(
    cells: gpd.GeoDataFrame,
    raster: Path,
    stats: list[str],
    all_touched: bool = True,
    nodata: float | None = None,
) -> list[dict]:
    """Zonal stats for every cell, in the raster's CRS.

    ``nodata`` defaults to the raster's own nodata value.
    """
    with rasterio.open(raster) as src:
        crs, raster_nodata = src.crs, src.nodata
    return zonal_stats(
        cells.to_crs(crs),
        str(raster),
        stats=stats,
        nodata=raster_nodata if nodata is None else nodata,
        all_touched=all_touched,
    )
