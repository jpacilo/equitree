"""Google Earth Engine exports (needs ``uv sync --extra gee`` and ``earthengine authenticate``)."""

from __future__ import annotations

from pathlib import Path

from equitree.config import CRS_WGS84


def _init_aoi(aoi_geojson: Path):
    import os

    import ee
    import geemap

    # Earth Engine needs a registered Cloud project: EE_PROJECT, else the one set with
    # `earthengine set_project`.
    project = os.environ.get("EE_PROJECT") or None
    try:
        ee.Initialize(project=project)
    except Exception:  # first run on a machine
        ee.Authenticate()
        ee.Initialize(project=project)
    # geemap >= 0.39 moved geojson_to_ee out of the top-level namespace
    geojson_to_ee = getattr(geemap, "geojson_to_ee", None) or __import__("geemap.coreutils", fromlist=["x"]).geojson_to_ee
    fc = geojson_to_ee(str(aoi_geojson))
    return ee, geemap, ee.FeatureCollection(fc.geometry()).geometry()


def fetch_ndvi_sentinel2(
    aoi_geojson: Path, out_tif: Path, year: int, scale: int, scl_keep: tuple[int, ...]
) -> None:
    """Annual median NDVI from Sentinel-2 SR (harmonized), masked by the SCL band.

    ESA SCL legend: 3 cloud shadow, 4 vegetation, 5 bare soil, 6 water,
    7 unclassified, 8/9 cloud medium/high, 10 cirrus, 11 snow.

    The default keeps ``(4, 5, 7)``. The first run used ``(5, 6, 8)``, one off from
    the legend, which dropped vegetation; see docs/methodology.md.
    """
    ee, geemap, aoi = _init_aoi(aoi_geojson)
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(aoi)
        .select(["B4", "B8", "SCL"])
    )

    def mask_scl(img):
        scl = img.select("SCL")
        keep = scl.eq(scl_keep[0])
        for c in scl_keep[1:]:
            keep = keep.Or(scl.eq(c))
        return img.updateMask(keep)

    ndvi = s2.map(mask_scl).median().normalizedDifference(["B8", "B4"]).rename("ndvi").clip(aoi)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    geemap.ee_export_image(
        ndvi, filename=str(out_tif), scale=scale, crs=CRS_WGS84, region=aoi, file_per_band=False
    )


def fetch_ntl_viirs(aoi_geojson: Path, out_tif: Path, year: int, scale: int) -> None:
    """Annual median of the EOG monthly VIIRS DNB composites (Suomi NPP), VCMCFG.

    VCMCFG leaves out stray-light-affected data (the stray-light-corrected
    version is VCMSLCFG) and, unlike EOG's annual product, is not filtered for
    short-lived lights such as fires or boats; the annual median dampens those.
    Negative radiances are clipped to 0."""
    ee, geemap, aoi = _init_aoi(aoi_geojson)
    img = (
        ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .select("avg_rad")
        .median()
        .clip(aoi)
        .max(0)
    )
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    geemap.ee_export_image(
        img, filename=str(out_tif), scale=scale, crs=CRS_WGS84, region=aoi, file_per_band=False
    )
