"""14 - Analysis-ready H3 table + wealth index.

Joins the study grid with population, NTL, building density, NDVI and per-cell
GVI; keeps populated cells with >= ``min_gvi_panos`` panoramas; adds the PCA
wealth index and greenery z-scores; tags each cell with its barangay.

in : interim H3 layers, gvi_pano.parquet, pano_to_h3.parquet, barangay_bounds.geojson
out: data/processed/<city>/analysis_cells.parquet, reports/<city>/tables/wealth_index.json
"""

import json

import geopandas as gpd

from equitree.analysis.dataset import build_analysis_cells
from equitree.geo.boundaries import primary_barangay
from equitree.utils import get_logger, script_args, should_skip, write_json
from equitree.viz.maps import layer_panel, wealth_inputs
from equitree.viz.style import save

log = get_logger("14_build_analysis_dataset")


def main() -> None:
    cfg, args = script_args(__doc__)
    p = cfg.paths
    if should_skip([p.analysis_cells, p.tables / "wealth_index.json"], args.force, log):
        return

    cells, wealth, counts = build_analysis_cells(p, cfg.analysis)
    brgy = gpd.read_file(p.barangay_bounds)
    cells = cells.merge(primary_barangay(brgy, cells), on="h3_uid", how="left")
    cells.to_parquet(p.analysis_cells)
    write_json(wealth, p.tables / "wealth_index.json")
    (p.tables / "cell_counts.json").write_text(json.dumps(counts, indent=2))

    bounds = gpd.read_file(p.city_bounds)
    save(layer_panel(cells, bounds), p.figures / "analysis_layers.png")
    save(wealth_inputs(cells, bounds), p.figures / "wealth_index_inputs.png")
    log.info("cells: %s", counts)
    log.info(
        "wealth index: PC1 explains %.1f%% (loadings %s); population %.0f",
        100 * wealth.explained_variance_ratio[0],
        wealth.pc1_loadings,
        cells.pop_sum.sum(),
    )


if __name__ == "__main__":
    main()
