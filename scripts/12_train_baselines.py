"""12 - Classical baselines: Otsu thresholding and a pixel-wise linear SVM.

Both use the same 80/20 train/val holdout (seeded shuffle) and the same test
views as the deep models, so the four model cards are directly comparable.

in : data/raw/labels/<city>/{train,test}
out: models/{otsu,linear_svm}.card.json, models/linear_svm.joblib
"""

import joblib

from equitree.schemas.segmentation import ModelCard
from equitree.segmentation.baselines import LinearSVMSegmentor, OtsuSegmentor, evaluate_predictor
from equitree.segmentation.data import holdout_indices, load_split
from equitree.utils import get_logger, script_args, should_skip, write_json

log = get_logger("12_train_baselines")


def main() -> None:
    cfg, args = script_args(
        __doc__, lambda a: a.add_argument("--only", choices=["otsu", "linear_svm"], default=None)
    )
    p, seg = cfg.paths, cfg.segmentation
    todo = [args.only] if args.only else ["otsu", "linear_svm"]
    todo = [m for m in todo if not should_skip(p.model(f"{m}.card.json"), args.force, log)]
    if not todo:
        return

    x_all, y_all = load_split(p.labels, "train", seg.img_size)
    x_test, y_test = load_split(p.labels, "test", seg.img_size)
    tr, va = holdout_indices(len(x_all), seg.val_split, seg.seed)
    x_tr, y_tr, x_va, y_va = x_all[tr], y_all[tr], x_all[va], y_all[va]

    for name in todo:
        if name == "otsu":
            m = OtsuSegmentor()
            family, desc, artifact = "classical_cv", "Otsu threshold on HSV saturation + morphology", None
        else:
            m = LinearSVMSegmentor(seed=seg.seed).fit(x_tr, y_tr)
            artifact = p.model("linear_svm.joblib")
            joblib.dump({"scaler": m.scaler, "clf": m.clf, "config": m.config()}, artifact)
            family, desc, artifact = (
                "classical_ml",
                "Linear SVM on per-pixel RGB/HSV/ExG features",
                artifact.name,
            )
        val = evaluate_predictor(m.predict, x_va, y_va)
        test = evaluate_predictor(m.predict, x_test, y_test)
        card = ModelCard(
            name=name,
            family=family,
            description=desc,
            config=m.config(),
            n_train=len(tr),
            n_val=len(va),
            n_test=len(x_test),
            val_metrics=val,
            test_metrics=test,
            artifact=artifact,
        )
        write_json(card, p.model(f"{name}.card.json"))
        log.info(
            "%s test: mIoU %.4f | Dice %.4f | P %.4f | R %.4f",
            name,
            test.miou,
            test.dice,
            test.precision,
            test.recall,
        )


if __name__ == "__main__":
    main()
