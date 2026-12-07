"""17 - Compile results.json.

``reports/<city>/results.json`` (:class:`StudyResults`) is the single source of
every reported number.

in : reports/<city>/tables/*.json, analysis_cells, rq2_lisa_cells, h3 layers, model cards
out: reports/<city>/results.json
"""

import json

import geopandas as gpd

from equitree.schemas import (
    ModelCard,
    RQ1Results,
    RQ2Results,
    StudyResults,
    SVICoverage,
    WealthIndexSummary,
)
from equitree.utils import get_logger, script_args, write_json

log = get_logger("17_export_results")
MODEL_ORDER = ["deeplabv3_mobilenetv3", "fcn_resnet50", "linear_svm", "otsu"]


def main() -> None:
    cfg, _ = script_args(__doc__)
    p, a, area = cfg.paths, cfg.analysis, cfg.study_area
    t = p.tables

    cards = []
    for name in MODEL_ORDER:
        f = p.model(f"{name}.card.json")
        if f.exists():
            cards.append(ModelCard.model_validate_json(f.read_text()))
        else:
            log.warning("no model card for %s (run scripts 10/11)", name)

    cells = gpd.read_parquet(p.analysis_cells)
    res = StudyResults(
        city_code=area.city_code,
        city_name=area.city_name,
        h3_resolution=area.h3_resolution,
        n_cells=len(cells),
        population=float(cells.pop_sum.sum()),
        filters={
            "min_population_exclusive": a.min_population,
            "min_gvi_panos": a.min_gvi_panos,
            "min_cells_per_barangay": a.min_cells_per_barangay,
            **{f"cells_{k}": v for k, v in json.loads((t / "cell_counts.json").read_text()).items()},
        },
        svi=SVICoverage.model_validate_json((t / "svi_coverage.json").read_text()),
        segmentation=cards,
        wealth=WealthIndexSummary.model_validate_json((t / "wealth_index.json").read_text()),
        rq1=RQ1Results.model_validate_json((t / "rq1.json").read_text()),
        rq2=RQ2Results.model_validate_json((t / "rq2.json").read_text()),
    )
    write_json(res, p.results_json)

    r1, r2 = res.rq1, res.rq2
    log.info(
        "results.json: %d cells, pop %.0f, CI NDVI %+.4f GVI %+.4f, %d barangays, LISA %d cells",
        res.n_cells,
        res.population,
        r1.city.ci_ndvi,
        r1.city.ci_gvi,
        r1.barangay_summary.n_barangays,
        r2.ndvi.n_cells,
    )


if __name__ == "__main__":
    main()
