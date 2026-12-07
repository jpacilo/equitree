"""03 - VIIRS nighttime lights -> H3 (wealth-index input).

Fetches the annual-median raster from Earth Engine only if it is not on disk.

in : data/raw/gee/<city>/viirs_ntl_<year>.tif (fetched if missing), h3_cells_all.parquet
out: h3_nightlights.parquet
"""

import geopandas as gpd

from equitree.features.rasters import nightlights_to_cells
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("03_add_nightlights")


def main() -> None:
    cfg, args = script_args(__doc__)
    p, n = cfg.paths, cfg.nightlights
    if should_skip(p.h3_nightlights, args.force, log):
        return

    tif = p.ntl_tif(n.year)
    if not tif.exists():
        from equitree.geo.gee import fetch_ntl_viirs

        log.info("fetching VIIRS %d from Earth Engine", n.year)
        fetch_ntl_viirs(p.city_bounds, tif, n.year, n.scale_m)

    df = nightlights_to_cells(gpd.read_parquet(p.h3_cells_all), tif)
    df.to_parquet(p.h3_nightlights, index=False)
    log.info("NTL: %d cells, ntl_log median %.2f", len(df), df.ntl_log.median())


if __name__ == "__main__":
    main()
