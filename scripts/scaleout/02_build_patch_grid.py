"""Scale-out 02 - 10 m x 10 m patch grids for Metro Manila cities.

    uv run scripts/scaleout/02_build_patch_grid.py                 # all 16 cities
    uv run scripts/scaleout/02_build_patch_grid.py --city-id 137404

One GeoPackage layer per city (re-running a city replaces its layer).
Note: all 16 cities give ~6.2 M patches (~1.5 GB).

in : data/interim/metro_manila/cities.geojson
out: data/interim/metro_manila/patches.gpkg
"""

import argparse

import geopandas as gpd

from equitree.config import PROJECT_ROOT
from equitree.scaleout.patches import GRID_SIZE_M, build_patch_grid
from equitree.utils import get_logger

log = get_logger("scaleout.02_patches")
DIR = PROJECT_ROOT / "data/interim/metro_manila"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city-id", action="append", help="GADM CC_2 code (repeatable); default: all")
    ap.add_argument("--grid-m", type=int, default=GRID_SIZE_M)
    args = ap.parse_args()

    cities = gpd.read_file(DIR / "cities.geojson")
    ids = args.city_id or cities.CC_2.tolist()
    out = DIR / "patches.gpkg"
    for cid in ids:
        city = cities.loc[cid == cities.CC_2]
        if city.empty:
            raise SystemExit(f"unknown city id {cid}; valid: {', '.join(cities.CC_2)}")
        patches = build_patch_grid(city, args.grid_m)
        patches.to_file(out, layer=f"city_{cid}", driver="GPKG")
        log.info(
            "%s (%s): %d patches, %.0f%% full-size",
            city.NAME_2.iloc[0],
            cid,
            len(patches),
            100 * (patches.patch_area_sqm > 0.999 * args.grid_m**2).mean(),
        )


if __name__ == "__main__":
    main()
