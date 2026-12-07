"""09 - Panorama -> H3 mapping, wealth strata and the labelling sample.

1. map every panorama (via its query site) to its H3 cell and stratum
   ``NTL-<quintile>__BUILT-<low|high>``
2. draw ``label_frac`` of panoramas per stratum (candidates for labelling)
3. check the frozen, human-labelled split (``labels/<city>/label_split.csv``,
   1 row per panorama, 4 views each) against the schema and the candidates

The final train/test assignment is a frozen input: masks were made by hand in
Roboflow and re-split once (Oct 2025, ``svi.split.stratified_split``) before
training. ``--resplit`` re-derives it into interim/ for comparison only.

in : svi_metadata, svi_sites, h3_cells_all, h3_nightlights, h3_buildings_highconf
out: pano_to_h3.parquet, label_candidates.parquet
"""

import geopandas as gpd
import pandas as pd

from equitree.features.buildings import built_bin
from equitree.features.rasters import ntl_quintile
from equitree.schemas.segmentation import LabelRecord
from equitree.schemas.svi import PanoStatus
from equitree.svi.gsv import load_views
from equitree.svi.split import make_strata, sample_candidates, stratified_split
from equitree.utils import get_logger, script_args, validate_frame

log = get_logger("09_make_label_split")


def main() -> None:
    cfg, args = script_args(__doc__, lambda a: a.add_argument("--resplit", action="store_true"))
    p, ls = cfg.paths, cfg.label_split

    views = load_views(p.svi_metadata)
    panos = views.loc[views.status == PanoStatus.OK, ["pano_id", "svi_uid"]].drop_duplicates()

    ntl = pd.read_parquet(p.h3_nightlights)
    bld = pd.read_parquet(p.h3_buildings_conf)
    enrich = pd.DataFrame({"h3_uid": bld.h3_uid, "built_bin": built_bin(bld)}).merge(
        pd.DataFrame({"h3_uid": ntl.h3_uid, "ntl_quintile": ntl_quintile(ntl)}), on="h3_uid"
    )
    sites = gpd.read_parquet(p.svi_sites)
    cells = gpd.read_parquet(p.h3_cells_all)
    site_h3 = pd.DataFrame(sites.sjoin(cells, how="inner")[["svi_uid", "h3_uid"]]).drop_duplicates()

    df = panos.merge(site_h3, on="svi_uid").merge(enrich, on="h3_uid")
    assert df.pano_id.is_unique, "a panorama mapped to several cells"
    df["stratum"] = make_strata(df.ntl_quintile, df.built_bin)
    df = df.sort_values("svi_uid").reset_index(drop=True)
    df.to_parquet(p.pano_h3, index=False)
    log.info(
        "%d panoramas -> %d H3 cells (%d panos outside the grid dropped)",
        len(df),
        df.h3_uid.nunique(),
        len(panos) - len(df),
    )

    cand = sample_candidates(df, ls.label_frac, ls.candidate_seed)
    cand.to_parquet(p.label_candidates, index=False)
    n_cand = int(cand.is_candidate.sum())

    labels = pd.read_csv(p.label_split).rename(columns={"h3_res9_uid": "h3_uid", "ML_split": "ml_split"})
    validate_frame(labels, LabelRecord, "label_split")
    inside = labels.pano_id.isin(cand.loc[cand.is_candidate, "pano_id"]).mean()
    log.info(
        "candidates: %d panos; labelled: %d (%s); %.0f%% of labelled panos are candidates",
        n_cand,
        len(labels),
        labels.ml_split.value_counts().to_dict(),
        100 * inside,
    )

    if args.resplit:
        rs = labels.assign(ml_split_rederived=stratified_split(labels, ls.test_frac, ls.split_seed))
        agree = (rs.ml_split == rs.ml_split_rederived).mean()
        rs.to_csv(p.interim / "label_split_rederived.csv", index=False)
        log.info("re-derived split agrees with frozen split on %.1f%% of panos", 100 * agree)


if __name__ == "__main__":
    main()
