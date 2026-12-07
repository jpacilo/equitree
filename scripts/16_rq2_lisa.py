"""16 - RQ2: where do wealth and greenery cluster (bivariate LISA)?

H3 1-ring weights (row-standardised, isolates dropped); bivariate local
Moran's I of wealth vs neighbours' NDVI / GVI with 999 permutations.

in : analysis_cells.parquet, h3_cells.parquet, city_bounds.geojson
out: reports/<city>/tables/{rq2.json, rq2_lisa_cells.parquet}, figures/rq2_*.png
"""

import geopandas as gpd
import numpy as np

from equitree.analysis.lisa import bivariate_lisa, prepare
from equitree.schemas.analysis import RQ2Results
from equitree.utils import get_logger, script_args, write_json
from equitree.viz import rq2 as plots
from equitree.viz.style import save

log = get_logger("16_rq2_lisa")


def main() -> None:
    cfg, _ = script_args(__doc__)
    p, a = cfg.paths, cfg.analysis
    cells, w, n_iso = prepare(gpd.read_parquet(p.analysis_cells), a.lisa_k_ring)

    np.random.seed(a.lisa_seed)  # once, then NDVI before GVI (as published)
    kw = dict(alpha=a.lisa_alpha, permutations=a.lisa_permutations, seed=a.lisa_seed, n_isolates=n_iso)
    out_ndvi, res_ndvi = bivariate_lisa(cells, w, "ndvi", **kw)
    out_gvi, res_gvi = bivariate_lisa(cells, w, "gvi", **kw)

    lisa = out_ndvi.merge(out_gvi.drop(columns="pop_sum"), on="h3_uid")
    lisa = lisa.merge(cells[["h3_uid", "wealth_index", "ndvi_mean_z", "gvi_mean_z"]], on="h3_uid")
    agree = int((lisa.cluster_ndvi == lisa.cluster_gvi).sum())
    res = RQ2Results(ndvi=res_ndvi, gvi=res_gvi, agreement_n=agree, agreement_rate=agree / len(lisa))
    write_json(res, p.tables / "rq2.json")
    lisa.to_parquet(p.lisa_cells, index=False)

    grid = gpd.read_parquet(p.h3_cells)
    bounds = gpd.read_file(p.city_bounds)
    cl = cells.merge(lisa[["h3_uid", "cluster_ndvi", "cluster_gvi"]], on="h3_uid")
    for m, r in (("ndvi", res_ndvi), ("gvi", res_gvi)):
        save(
            plots.cluster_map(lisa, f"cluster_{m}", f"Bivariate LISA: wealth vs {m.upper()}", grid, bounds),
            p.figures / f"rq2_lisa_map_{m}.png",
        )
        save(plots.moran_scatter(cl, w, m, r), p.figures / f"rq2_moran_scatter_{m}.png")
    save(plots.agreement_map(lisa, grid, bounds), p.figures / "rq2_lisa_agreement.png")
    save(plots.cluster_shares(res_ndvi, res_gvi), p.figures / "rq2_cluster_shares.png")

    log.info("%d cells (%d isolates dropped), mean neighbours %.3f", len(cells), n_iso, w.mean_neighbors)
    for r in (res_ndvi, res_gvi):
        log.info(
            "%s: mean local I %.3f, Moran BV %.3f (p %.3f); %s",
            r.metric.upper(),
            r.mean_local_i,
            r.moran_bv_i,
            r.moran_bv_p_sim,
            {c.cluster: c.n_cells for c in r.clusters},
        )
    log.info("NDVI/GVI cluster agreement: %d / %d cells (%.1f%%)", agree, len(lisa), 100 * agree / len(lisa))


if __name__ == "__main__":
    main()
