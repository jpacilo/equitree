"""07 - Sample SVI query sites on the drive network (frozen input).

The published sites (5,936, >=100 m apart) were drawn without a seed, so they
are kept as a raw input; re-sampling (``--force``) uses ``svi.sampling_seed``
and will give a different -- equally valid -- set of sites.

in : data/raw/osm/<city>/drive.graphml
out: data/raw/svi/<city>/svi_sites.parquet
"""

import geopandas as gpd
import osmnx as ox

from equitree.schemas.svi import SVISite
from equitree.svi.sampling import sample_points_on_network
from equitree.utils import get_logger, script_args, should_skip, validate_frame

log = get_logger("07_sample_svi_sites")


def main() -> None:
    cfg, args = script_args(__doc__)
    p, s = cfg.paths, cfg.svi
    if not should_skip(p.svi_sites, args.force, log):
        sites = sample_points_on_network(
            ox.load_graphml(p.street_graph), s.min_interpoint_distance_m, s.max_samples, s.sampling_seed
        )
        p.svi_sites.parent.mkdir(parents=True, exist_ok=True)
        sites.to_parquet(p.svi_sites)

    sites = gpd.read_parquet(p.svi_sites)
    validate_frame(
        sites.assign(lat=sites.geometry.y, lng=sites.geometry.x)[["svi_uid", "lat", "lng"]], SVISite
    )
    log.info("%d SVI sites (validated)", len(sites))


if __name__ == "__main__":
    main()
