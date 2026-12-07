"""02 - Google Open Buildings -> study grid filter + building density.

1. clip footprints to the city
2. high-confidence stats on the full grid -> drop cells with no building
   (non-residential: water, parks, watershed) and then spatial isolates
3. building density from *all* footprints on the study grid (wealth-index input)

in : data/raw/buildings/339_buildings.csv.gz, h3_cells_all.parquet
out: buildings.parquet, h3_buildings_highconf.parquet, h3_cells.parquet, h3_buildings.parquet
"""

import geopandas as gpd

from equitree.features.buildings import aggregate_to_cells, load_buildings
from equitree.geo.h3grid import drop_isolates
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("02_add_buildings")


def main() -> None:
    cfg, args = script_args(__doc__)
    p, b = cfg.paths, cfg.buildings
    outs = [p.buildings, p.h3_buildings_conf, p.h3_cells, p.h3_buildings]
    if should_skip(outs, args.force, log):
        return

    city = gpd.read_file(p.city_bounds)
    if p.buildings.exists() and not args.force:
        buildings = gpd.read_parquet(p.buildings)
    else:
        log.info("reading %s (large, prefiltered by bbox)", p.buildings_csv.name)
        buildings = load_buildings(p.buildings_csv, city)
        buildings.to_parquet(p.buildings)
    log.info("%d footprints in %s", len(buildings), cfg.study_area.city_name)

    cells_all = gpd.read_parquet(p.h3_cells_all)
    highconf = aggregate_to_cells(buildings, cells_all, b.grid_filter_min_confidence)
    highconf.to_parquet(p.h3_buildings_conf)

    built = set(highconf.loc[highconf.building_count > 0, "h3_uid"])
    kept = set(drop_isolates([c for c in cells_all.h3_uid if c in built]))
    cells = cells_all.loc[cells_all.h3_uid.isin(kept)].reset_index(drop=True)
    cells.to_parquet(p.h3_cells)
    log.info("study grid: %d -> %d built-up -> %d non-isolated cells", len(cells_all), len(built), len(cells))

    density = aggregate_to_cells(buildings, cells, b.density_min_confidence)
    density.to_parquet(p.h3_buildings)
    log.info("building density: median %.1f%%", density.building_density.median())


if __name__ == "__main__":
    main()
