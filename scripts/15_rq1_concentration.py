"""15 - RQ1: how unequally is greenery exposure shared across wealth?

City and barangay concentration indices (NDVI & GVI), exposure shares of the
poorest / richest, quintile means, and figures (city + one per barangay).

in : analysis_cells.parquet, h3_cells.parquet, barangay_bounds.geojson
out: reports/<city>/tables/{rq1.json, rq1_barangay_ci.csv}, figures/rq1_*.png
"""

import geopandas as gpd
import pandas as pd

from equitree.analysis.concentration import barangay_cis, ci_result, exposure_shares, quintile_table
from equitree.geo.boundaries import barangay_membership
from equitree.schemas.analysis import BarangaySummary, RQ1Results
from equitree.utils import get_logger, script_args, slugify, write_json
from equitree.viz import rq1 as plots
from equitree.viz.style import save

log = get_logger("15_rq1_concentration")


def main() -> None:
    cfg, args = script_args(__doc__, lambda a: a.add_argument("--no-barangay-figures", action="store_true"))
    p, a = cfg.paths, cfg.analysis
    cells = gpd.read_parquet(p.analysis_cells)

    city = ci_result(cells, "city", cfg.study_area.city_code, cfg.study_area.city_name)
    shares = {m: exposure_shares(cells, m) for m in ("ndvi", "gvi")}

    brgy = gpd.read_file(p.barangay_bounds)
    membership = barangay_membership(brgy, gpd.read_parquet(p.h3_cells))
    grid_counts = membership.groupby("barangay_code").h3_uid.nunique()
    brgys = barangay_cis(cells, membership, grid_counts, a.min_cells_per_barangay)

    by_gvi = sorted(brgys, key=lambda b: b.ci_gvi)
    summary = BarangaySummary(
        n_barangays=len(brgys),
        min_cells=a.min_cells_per_barangay,
        share_pro_rich_ndvi=sum(b.ci_ndvi > 0 for b in brgys) / len(brgys),
        share_pro_rich_gvi=sum(b.ci_gvi > 0 for b in brgys) / len(brgys),
        ci_ndvi_range=(min(b.ci_ndvi for b in brgys), max(b.ci_ndvi for b in brgys)),
        ci_gvi_range=(by_gvi[0].ci_gvi, by_gvi[-1].ci_gvi),
        most_pro_poor_gvi=by_gvi[0].name,
        most_pro_rich_gvi=by_gvi[-1].name,
    )
    res = RQ1Results(
        city=city,
        exposure_shares=shares,
        quintiles=quintile_table(cells),
        barangay_summary=summary,
        barangays=brgys,
    )
    write_json(res, p.tables / "rq1.json")
    pd.DataFrame([b.model_dump() for b in brgys]).to_csv(p.barangay_ci, index=False)

    save(plots.curve_with_boxplots(cells, city), p.figures / "rq1_city__with_boxplots.png")
    save(plots.city_curve(cells, city), p.figures / "rq1_city_curve.png")
    save(plots.ci_distribution(brgys, city), p.figures / "rq1_barangay_ci_distribution.png")
    if not args.no_barangay_figures:
        for b in brgys:
            sub = cells.loc[cells.h3_uid.isin(membership.loc[membership.barangay_code == b.code, "h3_uid"])]
            save(
                plots.curve_with_boxplots(sub, b),
                p.figures / "barangay" / f"barangay__{slugify(b.name)}_with_boxplots.png",
            )

    log.info("city CI: NDVI %+.4f | GVI %+.4f", city.ci_ndvi, city.ci_gvi)
    for m, s in shares.items():
        log.info(
            "%s exposure: poorest 20%% get %.1f%%, richest 20%% get %.1f%%",
            m.upper(),
            100 * s.poorest_20,
            100 * s.richest_20,
        )
    log.info(
        "%d barangays; GVI CI from %+.3f (%s) to %+.3f (%s)",
        len(brgys),
        by_gvi[0].ci_gvi,
        by_gvi[0].name,
        by_gvi[-1].ci_gvi,
        by_gvi[-1].name,
    )


if __name__ == "__main__":
    main()
