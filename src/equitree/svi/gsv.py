"""Google Street View Static API client.

For each site: one *metadata* call snaps the point to the latest available
panorama (free), then one *image* call per heading (billed). Images already on
disk are never re-downloaded.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from tqdm import tqdm

from equitree.schemas.svi import PanoStatus, SVIRequest, SVIView, image_filename

META_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
IMG_URL = "https://maps.googleapis.com/maps/api/streetview"
_BACKOFF_S = 0.4


class StreetViewClient:
    def __init__(self, api_key: str, request: SVIRequest, timeout_s: int = 15, retries: int = 3):
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is not set (see .env.example)")
        self.key = api_key
        self.request = request
        self.timeout = timeout_s
        self.retries = retries
        self.session = requests.Session()

    def _get(self, url: str, params: dict) -> tuple[requests.Response | None, str | None]:
        err = None
        for _ in range(self.retries):
            try:
                r = self.session.get(url, params={**params, "key": self.key}, timeout=self.timeout)
                if r.status_code == 200:
                    return r, None
                err = f"HTTP_{r.status_code}"
            except requests.RequestException as e:
                err = f"EXC_{type(e).__name__}"
            time.sleep(_BACKOFF_S)
        return None, err

    def metadata(self, lat: float, lng: float) -> dict:
        r, err = self._get(META_URL, {"location": f"{lat},{lng}", "source": self.request.source})
        if r is None:
            return {"status": PanoStatus.REQUEST_FAILED, "error": err}
        j = r.json()
        loc = j.get("location", {})
        return {
            "status": PanoStatus(j.get("status", "UNKNOWN_ERROR")),
            "pano_id": j.get("pano_id"),
            "capture_date": j.get("date"),
            "pano_lat": loc.get("lat"),
            "pano_lng": loc.get("lng"),
        }

    def image(self, pano_id: str, heading: int, out: Path) -> str | None:
        """Download one view; returns an error string or None on success."""
        if out.exists():
            return None
        q = self.request
        r, err = self._get(
            IMG_URL,
            {"size": q.size, "pano": pano_id, "heading": heading, "fov": q.fov, "pitch": q.pitch},
        )
        if r is None or not r.content:
            return err or "NO_CONTENT"
        out.write_bytes(r.content)
        return None

    def fetch_site(
        self, svi_uid: str, lat: float, lng: float, headings: list[int], out_dir: Path
    ) -> list[SVIView]:
        meta = self.metadata(lat, lng)
        now = datetime.now(UTC)
        views = []
        for h in headings:
            status, error = meta["status"], meta.get("error")
            if status == PanoStatus.OK:
                error = self.image(meta["pano_id"], h, out_dir / image_filename(meta["pano_id"], h))
                if error:
                    status = PanoStatus.DOWNLOAD_FAILED
            views.append(
                SVIView(
                    svi_uid=svi_uid,
                    pano_id=meta.get("pano_id"),
                    heading=h,
                    capture_date=meta.get("capture_date"),
                    pano_lat=meta.get("pano_lat"),
                    pano_lng=meta.get("pano_lng"),
                    status=status,
                    error=error,
                    request=self.request,
                    fetched_at=now,
                )
            )
        return views


def fetch_sites(
    client: StreetViewClient,
    sites: gpd.GeoDataFrame,
    headings: list[int],
    out_dir: Path,
    max_workers: int = 4,
) -> list[SVIView]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pts = sites.to_crs(4326)
    jobs = list(zip(pts.svi_uid, pts.geometry.y, pts.geometry.x, strict=True))
    views: list[SVIView] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(client.fetch_site, u, la, lo, headings, out_dir) for u, la, lo in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="SVI sites", unit="site"):
            views.extend(f.result())
    return views


def views_to_frame(views: list[SVIView]) -> pd.DataFrame:
    """Flatten validated views to the on-disk metadata table."""
    rows = []
    for v in views:
        d = v.model_dump(exclude={"request", "capture_month", "image_file"})
        d.update({f"req_{k}": val for k, val in v.request.model_dump().items()})
        d["status"] = v.status.value
        rows.append(d)
    return pd.DataFrame(rows).sort_values(["svi_uid", "heading"]).reset_index(drop=True)


def load_views(path: Path) -> pd.DataFrame:
    """Read SVI metadata, normalising the seed's legacy column names.

    Seed columns: pano_heading, pano_date, pano_status -> heading, capture_date, status.
    """
    df = pd.read_parquet(path)
    df = df.rename(columns={"pano_heading": "heading", "pano_date": "capture_date", "pano_status": "status"})
    df["heading"] = df["heading"].astype(int)
    return df
