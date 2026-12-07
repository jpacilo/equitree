"""08 - Google Street View metadata + images (frozen input; billed API).

If ``svi_metadata.parquet`` exists the API is not called: the table is
validated against :class:`SVIView` (capture date, status, pano coordinates),
image files are checked on disk, and a coverage summary is written. With
``--force`` (and GOOGLE_API_KEY set) sites are re-fetched; images already on
disk are never downloaded twice.

in : svi_sites.parquet
out: data/raw/svi/<city>/svi_metadata.parquet, data/raw/streetview/<city>/*.png,
     reports/<city>/tables/svi_coverage.json
"""

import os

import geopandas as gpd
import pandas as pd
from dotenv import load_dotenv

from equitree.schemas.svi import PanoStatus, SVICoverage, SVIRequest, SVIView, image_filename
from equitree.svi.gsv import StreetViewClient, fetch_sites, load_views, views_to_frame
from equitree.utils import get_logger, script_args, validate_frame, write_json

log = get_logger("08_fetch_svi")


def coverage(views: pd.DataFrame, n_sites: int, headings: list[int]) -> SVICoverage:
    ok = views.loc[views.status == PanoStatus.OK]
    dates = pd.to_datetime(ok.capture_date, format="%Y-%m")
    per_pano = ok.drop_duplicates("pano_id")
    return SVICoverage(
        n_sites_sampled=n_sites,
        n_sites_with_pano=ok.svi_uid.nunique(),
        n_panos=ok.pano_id.nunique(),
        n_views=len(ok),
        headings=headings,
        capture_date_min=dates.min().strftime("%Y-%m"),
        capture_date_max=dates.max().strftime("%Y-%m"),
        capture_date_median=pd.to_datetime(per_pano.capture_date, format="%Y-%m").median().strftime("%Y-%m"),
        views_by_capture_year={int(k): int(v) for k, v in dates.dt.year.value_counts().sort_index().items()},
    )


def main() -> None:
    cfg, args = script_args(__doc__)
    p, s = cfg.paths, cfg.svi
    sites = gpd.read_parquet(p.svi_sites)

    if args.force or not p.svi_metadata.exists():
        load_dotenv(cfg.root / ".env")
        req = SVIRequest(size=s.image_size, fov=s.fov, pitch=s.pitch)
        client = StreetViewClient(os.environ.get("GOOGLE_API_KEY", ""), req, s.timeout_s, s.retries)
        views = fetch_sites(client, sites, list(s.headings), p.svi_images, s.max_workers)
        p.svi_metadata.parent.mkdir(parents=True, exist_ok=True)
        views_to_frame(views).to_parquet(p.svi_metadata, index=False)

    views = load_views(p.svi_metadata)
    validate_frame(views, SVIView, "svi_metadata")
    ok = views.loc[views.status == PanoStatus.OK]
    missing = [
        f
        for f in (image_filename(a, b) for a, b in zip(ok.pano_id, ok.heading, strict=True))
        if not (p.svi_images / f).exists()
    ]
    if missing:
        log.warning("%d OK views have no image on disk, e.g. %s", len(missing), missing[:3])

    cov = coverage(views, len(sites), list(s.headings))
    write_json(cov, p.tables / "svi_coverage.json")
    log.info(
        "sites %d -> with pano %d (%.1f%%), %d views, captured %s..%s (median %s)",
        cov.n_sites_sampled,
        cov.n_sites_with_pano,
        100 * cov.site_hit_rate,
        cov.n_views,
        cov.capture_date_min,
        cov.capture_date_max,
        cov.capture_date_median,
    )


if __name__ == "__main__":
    main()
