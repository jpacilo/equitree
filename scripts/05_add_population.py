"""05 - WorldPop population -> H3 (exposure weights).

in : data/raw/population/worldpop_50048.tif, h3_cells_all.parquet
out: h3_population.parquet
"""

import geopandas as gpd

from equitree.features.rasters import population_to_cells
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("05_add_population")


def main() -> None:
    cfg, args = script_args(__doc__)
    p = cfg.paths
    if should_skip(p.h3_population, args.force, log):
        return
    df = population_to_cells(gpd.read_parquet(p.h3_cells_all), p.worldpop)
    df.to_parquet(p.h3_population, index=False)
    log.info("population: %d cells, total %.0f", len(df), df.pop_sum.sum())


if __name__ == "__main__":
    main()
