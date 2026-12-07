"""01 - Study-area boundaries and the full H3 grid.

in : data/raw/boundaries/hdx/phl_admbnda_adm{3,4}_*.shp
out: data/interim/<city>/{city_bounds,barangay_bounds}.geojson, h3_cells_all.parquet
"""

from equitree.geo.boundaries import load_barangays, load_city
from equitree.geo.h3grid import polyfill
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("01_build_h3_grid")


def main() -> None:
    cfg, args = script_args(__doc__)
    p, area = cfg.paths, cfg.study_area
    if should_skip([p.city_bounds, p.barangay_bounds, p.h3_cells_all], args.force, log):
        return

    city = load_city(p.admin_adm3, area.city_code)
    barangays = load_barangays(p.admin_adm4, area.city_code)
    cells = polyfill(city, area.h3_resolution)

    city.to_file(p.city_bounds, driver="GeoJSON")
    barangays.to_file(p.barangay_bounds, driver="GeoJSON")
    cells.to_parquet(p.h3_cells_all)
    log.info(
        "%s: %d barangays, %d H3 r%d cells", area.city_name, len(barangays), len(cells), area.h3_resolution
    )


if __name__ == "__main__":
    main()
