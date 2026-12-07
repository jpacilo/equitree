"""Sample SVI query points along the OSM drive network."""

from __future__ import annotations

import random

import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import Point
from shapely.strtree import STRtree

from equitree.config import CRS_METRIC, CRS_WGS84


def download_drive_network(area: gpd.GeoDataFrame) -> nx.MultiDiGraph:
    """OSM drivable network inside the city (simplified, largest component)."""
    return ox.graph_from_polygon(
        polygon=area.to_crs(CRS_WGS84).geometry.union_all(),
        network_type="drive",
        simplify=True,
        retain_all=False,
    )


def sample_points_on_network(
    graph: nx.MultiDiGraph,
    min_distance_m: float,
    max_samples: int,
    seed: int,
    max_retries: int = 10,
) -> gpd.GeoDataFrame:
    """Random points on edges, at least ``min_distance_m`` apart.

    For each edge longer than ``min_distance_m`` up to ``max_retries`` random
    positions are tried; a point is accepted if no accepted point is closer than
    ``min_distance_m``. Same algorithm as the seed, now seeded and using an
    STR-tree for the distance check (the seed was O(n^2)).
    """
    rng = random.Random(seed)
    edges = ox.graph_to_gdfs(graph, nodes=False, edges=True).to_crs(CRS_METRIC)
    accepted: list[Point] = []
    tree: STRtree | None = None
    pending: list[Point] = []  # accepted since the tree was last rebuilt

    def far_enough(p: Point) -> bool:
        if tree is not None and len(tree.query(p, predicate="dwithin", distance=min_distance_m)):
            return False
        return all(p.distance(q) >= min_distance_m for q in pending)

    for line in edges.geometry:
        if len(accepted) >= max_samples:
            break
        if line.length < min_distance_m:
            continue
        for _ in range(max_retries):
            p = line.interpolate(rng.uniform(0, line.length))
            if far_enough(p):
                accepted.append(p)
                pending.append(p)
                if len(pending) >= 256:
                    tree, pending = STRtree(accepted), []
            if len(accepted) >= max_samples:
                break

    gdf = gpd.GeoDataFrame(geometry=accepted, crs=CRS_METRIC).to_crs(CRS_WGS84)
    gdf.insert(0, "svi_uid", [f"S-{i:04d}" for i in range(len(gdf))])
    return gdf
