"""13 - Green View Index for every SVI image, pooled per panorama.

Per view, GVI = share of pixels the segmentation model labels vegetation.
Per panorama, GVI = vegetation pixels / all pixels over its headings (pixel-
pooled, so equal to the mean of the 4 views when all views are 640x640).
Panoramas geolocated outside the study region (``analysis.max_pano_lng``; one
user-contributed photosphere in Cebu) are dropped from the panorama table.
``--aggregate-only`` re-pools existing view predictions without inference.

in : models/<segmentation.checkpoint>, svi_metadata.parquet, streetview/<city>/*.png
out: gvi_view_predictions.parquet, gvi_pano.parquet
"""

import pandas as pd

from equitree.schemas.segmentation import PanoGVI, ViewPrediction
from equitree.schemas.svi import PanoStatus
from equitree.segmentation.inference import aggregate_panos, predict_views
from equitree.segmentation.models import load_for_inference
from equitree.svi.gsv import load_views
from equitree.utils import get_logger, script_args, should_skip, validate_frame

log = get_logger("13_predict_gvi")


def main() -> None:
    cfg, args = script_args(
        __doc__,
        lambda a: (
            a.add_argument("--limit", type=int, default=None, help="first N views (smoke test)"),
            a.add_argument("--aggregate-only", action="store_true"),
        ),
    )
    p, s = cfg.paths, cfg.segmentation
    outs = [p.gvi_views, p.gvi_panos]
    if args.aggregate_only:
        write_panos(pd.read_parquet(p.gvi_views), p, cfg.analysis.max_pano_lng)
        return
    if args.limit is None and should_skip(outs, args.force, log):
        return

    views = load_views(p.svi_metadata)
    views = views.loc[views.status == PanoStatus.OK].reset_index(drop=True)
    if args.limit:
        views = views.head(args.limit)

    model, ckpt = load_for_inference(p.model(s.checkpoint))
    log.info(
        "model %s (epoch %s, val mIoU %.4f) on %s",
        s.checkpoint,
        ckpt["epoch"],
        ckpt["val_miou"],
        next(model.parameters()).device,
    )
    preds = predict_views(model, views, p.svi_images, s.img_size, s.inference_batch_size)
    validate_frame(
        preds[["pano_id", "heading", "gvi", "veg_pixels", "total_pixels", "mean_veg_confidence"]],
        ViewPrediction,
    )
    if args.limit:
        log.info("smoke test OK: %d views, mean GVI %.4f (nothing written)", len(preds), preds.gvi.mean())
        return
    preds.to_parquet(p.gvi_views, index=False)
    write_panos(preds, p, cfg.analysis.max_pano_lng)


def write_panos(preds: pd.DataFrame, p, max_lng: float) -> None:
    panos = aggregate_panos(preds)
    out = panos.pano_lng >= max_lng
    if out.any():
        log.info(
            "dropping %d panorama(s) outside the study region: %s", out.sum(), panos.pano_id[out].tolist()
        )
    panos = panos.loc[~out].reset_index(drop=True)
    validate_frame(panos, PanoGVI)
    panos.to_parquet(p.gvi_panos, index=False)
    log.info(
        "%d views -> %d panoramas; GVI mean %.3f median %.3f",
        len(preds),
        len(panos),
        panos.gvi_mean.mean(),
        panos.gvi_mean.median(),
    )


if __name__ == "__main__":
    main()
