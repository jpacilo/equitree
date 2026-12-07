"""06 - OSM drivable street network (frozen input: downloaded once, Sep 2025).

OSM changes daily, so the graph used in the study is kept under data/raw and
only downloaded when missing.

in : city_bounds.geojson
out: data/raw/osm/<city>/drive.graphml
"""

import geopandas as gpd
import osmnx as ox

from equitree.svi.sampling import download_drive_network
from equitree.utils import get_logger, script_args, should_skip

log = get_logger("06_fetch_street_network")


def main() -> None:
    cfg, args = script_args(__doc__)
    p = cfg.paths
    if should_skip(p.street_graph, args.force, log):
        g = ox.load_graphml(p.street_graph)
        log.info("graph: %d nodes, %d edges", g.number_of_nodes(), g.number_of_edges())
        return
    g = download_drive_network(gpd.read_file(p.city_bounds))
    p.street_graph.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(g, p.street_graph)
    log.info("graph: %d nodes, %d edges", g.number_of_nodes(), g.number_of_edges())


if __name__ == "__main__":
    main()
