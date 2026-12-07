"""Scale-out 01 - Metro Manila city boundaries from GADM 4.1 (16 cities).

in : data/raw/boundaries/gadm/gadm41_PHL_2.json.zip
out: data/interim/metro_manila/cities.geojson
"""

import argparse

from equitree.config import PROJECT_ROOT
from equitree.scaleout.patches import load_metro_manila_cities
from equitree.utils import get_logger

log = get_logger("scaleout.01_bounds")
OUT = PROJECT_ROOT / "data/interim/metro_manila/cities.geojson"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cities = load_metro_manila_cities(PROJECT_ROOT / "data/raw/boundaries/gadm/gadm41_PHL_2.json.zip")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cities.to_file(OUT, driver="GeoJSON")
    log.info("%d cities: %s", len(cities), ", ".join(cities.NAME_2))


if __name__ == "__main__":
    main()
