"""10 - Check the hand-labelled masks before training (labelling is a manual step).

The pipeline pauses here. Labelling happens outside it:

1. label the views of step 09's candidates (``label_candidates.parquet``,
   ``is_candidate``) in Roboflow: SAM-assisted, human-checked binary masks
2. export "PNG Mask Semantic" and split the labelled panoramas 80/20 per stratum
   (``svi.split.stratified_split``) into ``data/raw/labels/<city>/{train,test}/``
3. record the split in ``data/raw/labels/<city>/label_split.csv``
   (pano_id, pano_id_roboflow, svi_uid, h3_res9_uid, stratum, ML_split)

This step then checks that every labelled panorama has all its headings as
image/mask pairs in the right split, that ``pano_id_roboflow`` follows Roboflow's
renaming, and that masks are binary and image-sized. It fails loudly otherwise,
so training never starts on incomplete labels.

in : data/raw/labels/<city>/{train,test}/, label_split.csv, label_candidates.parquet
out: reports/<city>/tables/label_summary.json
"""

import pandas as pd

from equitree.segmentation.labels import audit_labels
from equitree.utils import get_logger, script_args, write_json

log = get_logger("10_check_labels")


def main() -> None:
    cfg, _ = script_args(__doc__)
    p = cfg.paths
    if not p.label_split.exists():
        raise SystemExit(
            f"no labels yet: label the step-09 candidates, then add {p.label_split} (see --help)"
        )

    cand = None
    if p.label_candidates.exists():
        c = pd.read_parquet(p.label_candidates)
        cand = set(c.loc[c.is_candidate, "pano_id"])
    source = f"{p.labels.relative_to(cfg.root)} (Roboflow export, labelled by hand)"
    summary = audit_labels(p.labels, pd.read_csv(p.label_split), cfg.svi.headings, source, cand)
    write_json(summary, p.tables / "label_summary.json")

    for s in summary.splits:
        log.info(
            "%-5s %3d panoramas, %4d views, %.1f%% vegetation pixels",
            s.split,
            s.n_panos,
            s.n_views,
            100 * s.vegetation_share,
        )
    if summary.labelled_candidates is not None:
        log.info("%d labelled panoramas were drawn by step 09", summary.labelled_candidates)
    for msg in summary.problems:
        log.error(msg)
    if not summary.ok:
        raise SystemExit(f"{len(summary.problems)} label problems")


if __name__ == "__main__":
    main()
