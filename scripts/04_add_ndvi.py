"""04 - Sentinel-2 NDVI -> H3 (satellite greenery).

Fetches the annual-median raster from Earth Engine only if it is not on disk.
Read the SCL-mask note in configs/*.yaml before re-fetching.

in : data/raw/gee/<city>/s2_ndvi_<year>.tif (fetched if missing), h3_cells_all.parquet
out: h3_ndvi.parquet
"""

import geopandas as gpd

from equitree.features.rasters import ndvi_to_cells
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("04_add_ndvi")


def main() -> None:
    cfg, args = script_args(__doc__)
    p, n = cfg.paths, cfg.ndvi
    if should_skip(p.h3_ndvi, args.force, log):
        return

    tif = p.ndvi_tif(n.year)
    if not tif.exists():
        from equitree.geo.gee import fetch_ndvi_sentinel2

        log.info("fetching Sentinel-2 NDVI %d from Earth Engine (SCL keep=%s)", n.year, n.scl_keep)
        fetch_ndvi_sentinel2(p.city_bounds, tif, n.year, n.scale_m, n.scl_keep)

    df = ndvi_to_cells(gpd.read_parquet(p.h3_cells_all), tif, n.vegetation_threshold)
    df.to_parquet(p.h3_ndvi, index=False)
    log.info("NDVI: %d cells, mean %.3f", len(df), df.ndvi_mean.mean())


if __name__ == "__main__":
    main()
