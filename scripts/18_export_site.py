"""18 - Export the data behind the static site (site/data/).

The site is plain HTML + JS that only draws: every number it shows comes from
the files written here, and every number quoted in its prose is filled in and
checked by ``scripts/site_claims.py``. Cells are stored by H3 index only; the
browser derives the hexagons, so no geometry is shipped for them.

Adds the robustness checks of ``equitree.analysis.robustness`` (Gini, the
covariance form of the CI, bootstrap intervals, rank sensitivity, LISA
p-values under other rules, the street-level CI without user photo spheres, and with
fewer views per panorama or fewer panoramas per cell) and, when torch is installed, the architecture
of the champion segmentation model traced by a real forward pass.

in : results.json, analysis_cells, h3 layers, rq2_lisa_cells, gvi_pano, boundaries,
     s2 NDVI raster, WorldPop, Metro Manila cities, models/*.pth
out: site/data/*.json, site/data/ndvi.png
"""

import itertools
import json

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from equitree.analysis.dataset import gvi_per_cell
from equitree.geo.boundaries import barangay_membership
from equitree.analysis.lisa import QUADRANT, prepare
from equitree.analysis.robustness import (
    bh_reject,
    bootstrap_ci,
    ci_covariance,
    erreygers,
    gini,
    lisa_pvalues,
    rank_sensitivity,
)
from equitree.utils import get_logger, script_args

log = get_logger("18_export_site")
CLUSTER_CODE = {"N/S": 0, "HH": 1, "LH": 2, "LL": 3, "HL": 4}
# NDVI image ramp; the page's legend reads the same stops from summary.json
NDVI_RAMP = [(0.0, "#f4f1e4"), (0.1, "#dfe5b8"), (0.2, "#b5d48e"), (0.3, "#7cba6b"), (0.45, "#3d9354"), (0.6, "#13623a")]


def r(x, d=4):
    """Round for JSON; None stays None."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), d)


def col(values, d=4):
    return [r(v, d) for v in values]


def write(obj, path, compact=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":") if compact else None, ensure_ascii=False, indent=None if compact else 2))
    log.info("wrote %s (%.0f KB)", path.relative_to(path.parents[2]), path.stat().st_size / 1024)


# ---- cells ---------------------------------------------------------------------------


def export_cells(p, a, out):
    """Every cell of the city grid with the stage it left the pipeline at."""
    all_cells = gpd.read_parquet(p.interim / "h3_cells_all.parquet")[["h3_uid"]]
    grid = set(gpd.read_parquet(p.h3_cells).h3_uid)
    ana = gpd.read_parquet(p.analysis_cells)
    pop = pd.read_parquet(p.h3_population)[["h3_uid", "pop_sum"]]
    ntl = pd.read_parquet(p.h3_nightlights)[["h3_uid", "ntl_log"]]
    bld = pd.read_parquet(p.h3_buildings)[["h3_uid", "building_density"]]
    ndvi = pd.read_parquet(p.h3_ndvi)[["h3_uid", "ndvi_mean"]]
    gvi = gvi_per_cell(pd.read_parquet(p.gvi_panos), pd.read_parquet(p.pano_h3))[["h3_uid", "gvi_mean", "gvi_count"]]
    d = (
        all_cells.merge(pop, on="h3_uid", how="left")
        .merge(ntl, on="h3_uid", how="left")
        .merge(bld, on="h3_uid", how="left")
        .merge(ndvi, on="h3_uid", how="left")
        .merge(gvi, on="h3_uid", how="left")
        .merge(ana[["h3_uid", "wealth_index", "wealth_quintile", "barangay_code"]], on="h3_uid", how="left")
    )
    d["stage"] = np.where(d.h3_uid.isin(ana.h3_uid), 2, np.where(d.h3_uid.isin(grid), 1, 0))
    d = d.sort_values("h3_uid").reset_index(drop=True)

    # LISA: the study run is replayed (directed p) as a check; the site shows two-sided p and FDR
    lcells, w, _ = prepare(ana, a.lisa_k_ring)
    pub = pd.read_parquet(p.lisa_cells).set_index("h3_uid").loc[lcells.h3_uid]
    pv = lisa_pvalues(lcells, w, permutations=a.lisa_permutations, seed=a.lisa_seed)
    for m in ("ndvi", "gvi"):
        assert np.allclose(pv[m]["directed"], pub[f"{m}_p"]), f"{m}: replayed LISA does not match the published run"
    # 9,999 permutations, so FDR control is not limited by the smallest attainable p (2 / 1000)
    pv9 = lisa_pvalues(lcells, w, permutations=9999, seed=a.lisa_seed)

    from esda.moran import Moran_Local_BV  # noqa: F401  (imported by lisa_pvalues; z-scores below match esda)

    x = lcells.wealth_index.to_numpy(float)
    zx = (x - x.mean()) / x.std()
    lag = {}
    rules = {}
    for m in ("ndvi", "gvi"):
        y = lcells[f"{m}_mean_z"].to_numpy(float)
        zy = (y - y.mean()) / y.std()
        lag[m] = (zy, np.asarray(w.sparse @ zy).ravel())
        quad = pd.Series(pv[m]["q"]).map(QUADRANT).to_numpy()
        directed = np.where(pv[m]["directed"] < a.lisa_alpha, quad, "N/S")
        assert (directed == pub[f"cluster_{m}"].to_numpy()).all()
        rules[m] = {
            "two_sided": np.where(pv[m]["two-sided"] < a.lisa_alpha, quad, "N/S"),
            "fdr": np.where(bh_reject(pv9[m]["two-sided"], a.lisa_alpha), pd.Series(pv9[m]["q"]).map(QUADRANT).to_numpy(), "N/S"),
        }

    pos = {h: i for i, h in enumerate(d.h3_uid)}
    lpos = {h: i for i, h in enumerate(lcells.h3_uid)}
    n = len(d)
    lisa_idx = [lpos.get(h, -1) for h in d.h3_uid]

    def per_cell(arr, fill=None):
        return [arr[i] if i >= 0 else fill for i in lisa_idx]

    brgy = gpd.read_file(p.barangay_bounds)
    bcodes = sorted(brgy.ADM4_PCODE)
    bidx = {c: i for i, c in enumerate(bcodes)}
    # membership for every cell (not only analysis cells): the barangay holding the cell centroid
    cent = gpd.GeoDataFrame(
        {"h3_uid": d.h3_uid},
        geometry=gpd.points_from_xy(*zip(*[h3.cell_to_latlng(c)[::-1] for c in d.h3_uid], strict=True)),
        crs="EPSG:4326",
    )
    j = cent.sjoin(brgy[["ADM4_PCODE", "geometry"]], how="left", predicate="within").drop_duplicates("h3_uid")
    member = dict(zip(j.h3_uid, j.ADM4_PCODE, strict=True))
    bcell = [bidx.get(c, -1) if isinstance(c, str) else bidx.get(member.get(h), -1) for h, c in zip(d.h3_uid, d.barangay_code, strict=True)]

    neighbours = [[] for _ in range(n)]
    for i, h in enumerate(lcells.h3_uid):
        neighbours[pos[h]] = sorted(pos[lcells.h3_uid[k]] for k in w.neighbors[i])

    cells = {
        "n": n,
        "h3": d.h3_uid.tolist(),
        "stage": d.stage.tolist(),
        "pop": col(d.pop_sum, 1),
        "ntl": col(d.ntl_log, 4),
        "bd": col(d.building_density, 2),
        "ndvi": col(d.ndvi_mean, 4),
        "gvi": col(d.gvi_mean, 4),
        "gvin": [int(v) if pd.notna(v) else 0 for v in d.gvi_count],
        "wealth": col(d.wealth_index, 4),
        "wq": [int(v) if pd.notna(v) else None for v in d.wealth_quintile],
        "brgy": bcell,
        "lisa": [i >= 0 for i in lisa_idx],
        "zx": per_cell(col(zx, 4)),
        "nb": neighbours,
    }
    for m in ("ndvi", "gvi"):
        cells[f"z_{m}"] = per_cell(col(lag[m][0], 4))
        cells[f"lag_{m}"] = per_cell(col(lag[m][1], 4))
        cells[f"I_{m}"] = per_cell(col(pv[m]["Is"], 4))
        cells[f"p2_{m}"] = per_cell(col(pv[m]["two-sided"], 4))
        for rule, lab in rules[m].items():
            cells[f"c_{m}_{rule}"] = per_cell([CLUSTER_CODE[c] for c in lab], -1)
    write(cells, out / "cells.json")

    lisa_counts = {
        m: {
            rule: {c: int((lab == c).sum()) for c in CLUSTER_CODE}
            | {"pop_sig": float(lcells.pop_sum[lab != "N/S"].sum() / lcells.pop_sum.sum())}
            for rule, lab in rules[m].items()
        }
        for m in ("ndvi", "gvi")
    }
    return ana, bcodes, brgy, lisa_counts, len(lcells)


# ---- panoramas -----------------------------------------------------------------------

# Photo spheres uploaded by Google Maps users have IDs of this form; Google's own
# Street View panoramas have 22-character IDs. The Static API returns both unless
# a request sets source=outdoor, and the original fetch did not.
USER_PHOTOSPHERE = "CAoS"


def is_user_photosphere(pano_id: pd.Series) -> pd.Series:
    return pano_id.str.startswith(USER_PHOTOSPHERE)


def export_panos(p, a, out):
    """The map's panorama dots: Google's own panoramas only (user photo spheres are hidden)."""
    g = pd.read_parquet(p.gvi_panos)
    g = g[(g.pano_lng <= a.max_pano_lng) & ~is_user_photosphere(g.pano_id)].sort_values("pano_id").reset_index(drop=True)
    ym = g.capture_date.str.split("-", expand=True).astype(int)
    panos = {
        "n": len(g),
        "id": g.pano_id.tolist(),
        "lat": col(g.pano_lat, 5),
        "lng": col(g.pano_lng, 5),
        "gvi": col(g.gvi_mean, 3),
        "h": [col(g[f"gvi_view_{h}"], 3) for h in (0, 90, 180, 270)],
        "year": ym[0].tolist(),
        "month": ym[1].tolist(),
    }
    write(panos, out / "panos.json")
    return g


# ---- boundaries ----------------------------------------------------------------------


def rings(geom, tol):
    """Simplified polygon rings as [[lng, lat], ...] lists, 5 decimals (~1 m)."""
    geom = geom.simplify(tol, preserve_topology=True)
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    return [[[[round(x, 5), round(y, 5)] for x, y in ring.coords] for ring in [poly.exterior]] for poly in polys]


def export_bounds(p, res, brgy, bcodes, out):
    city = gpd.read_file(p.city_bounds).to_crs("EPSG:4326")
    ci = {b["code"]: b for b in res["rq1"]["barangays"]}
    by = brgy.set_index("ADM4_PCODE").loc[bcodes]
    feats = []
    for code, row in by.iterrows():
        b = ci.get(code)
        feats.append(
            {
                "code": code,
                "name": row.ADM4_EN,
                "rings": rings(row.geometry, 0.00008),
                "ci_ndvi": r(b["ci_ndvi"]) if b else None,
                "ci_gvi": r(b["ci_gvi"]) if b else None,
                "n_cells": b["n_cells"] if b else None,
                "pop": r(b["population"], 0) if b else None,
            }
        )
    write({"city": rings(city.geometry.union_all(), 0.00008), "barangays": feats}, out / "bounds.json")


# ---- NDVI image ----------------------------------------------------------------------


def export_ndvi_png(p, cfg, out):
    import rasterio
    from PIL import Image
    from rasterio.mask import mask as rmask

    city = gpd.read_file(p.city_bounds).to_crs("EPSG:4326")
    with rasterio.open(p.ndvi_tif(cfg.ndvi.year)) as src:
        arr, tr = rmask(src, city.geometry, crop=True, nodata=np.nan, filled=True)
    v = arr[0][::2, ::2]  # 10 m -> 20 m: plenty for a city-wide overlay
    stops = np.array([s for s, _ in NDVI_RAMP])
    rgb = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for _, c in NDVI_RAMP], float)
    vc = np.clip(np.nan_to_num(v, nan=0.0), stops[0], stops[-1])
    img = np.zeros((*v.shape, 4), np.uint8)
    for k in range(3):
        img[..., k] = np.interp(vc, stops, rgb[:, k]).astype(np.uint8)
    img[..., 3] = np.where(np.isfinite(v) & (v != 0), 255, 0)
    # palette PNG: the ramp has few distinct colours, so 64 levels lose nothing visible
    Image.fromarray(img, "RGBA").quantize(64, method=Image.Quantize.FASTOCTREE).save(out / "ndvi.png", optimize=True)
    h, wd = arr.shape[1:]
    west, north = tr.c, tr.f
    east, south = west + tr.a * wd, north + tr.e * h
    log.info("wrote ndvi.png %dx%d (%.0f KB)", img.shape[1], img.shape[0], (out / "ndvi.png").stat().st_size / 1024)
    vals = arr[0][np.isfinite(arr[0]) & (arr[0] != 0)]
    return {
        "bounds": [round(west, 6), round(south, 6), round(east, 6), round(north, 6)],
        "ramp": NDVI_RAMP,
        "pixel_max": r(vals.max(), 3),
        "pixel_p99": r(np.percentile(vals, 99), 3),
    }


# ---- street audits -------------------------------------------------------------------


# Panoramas shown in the street audits, per cluster (GVI, two-sided p < 0.05): chosen by
# hand as clear examples from a seeded random draw (six panoramas from distinct cells each).
# Empty: the most populous cells of each cluster, and in each the panorama closest to
# the cell's mean GVI.
STREET_AUDIT_SEED = {"HH": 8, "LL": 9}  # roll seed each group was chosen from
STREET_AUDIT_PANOS: dict[str, list[str]] = {
    "HH": ["Av5OLjpVxDmr4bfWdPDsmg", "VfJMOyTSKJ024yfuzcEEgA"],
    "LL": ["eCHiK-f5ujAggRnLd47Ang", "A_AynmOyqB9yqtLxwqtNZA"],
}


def street_candidates(p, a, C):
    """Google panoramas (no user photo spheres) in HH and LL cells (GVI, two-sided p < 0.05)."""
    g = pd.read_parquet(p.gvi_panos)
    g = g[(g.pano_lng <= a.max_pano_lng) & ~is_user_photosphere(g.pano_id)]
    j = pd.read_parquet(p.pano_h3)[["pano_id", "h3_uid"]].merge(g, on="pano_id")
    cell = {h: i for i, h in enumerate(C["h3"])}
    j["i"] = j.h3_uid.map(cell)
    j = j.dropna(subset=["i"]).astype({"i": int})
    code = {v: k for k, v in CLUSTER_CODE.items()}
    j["cluster"] = [code.get(C["c_gvi_two_sided"][i]) for i in j.i]
    return j[j.cluster.isin(["HH", "LL"])].reset_index(drop=True)


def street_strip(model, p, pano, published, view_px=320):
    """Run the model on a panorama's four views: (JPEG strip, RGBA mask array, per-view GVI).

    Fails if the predicted vegetation share of a view differs from its published GVI.
    """
    import torch
    from PIL import Image

    from equitree.schemas.svi import image_filename
    from equitree.segmentation.data import to_tensor

    imgs = [Image.open(p.svi_images / image_filename(pano, h)).convert("RGB") for h in HEADINGS]
    with torch.no_grad():
        pred = model(torch.cat([to_tensor(np.asarray(im)) for im in imgs]))["out"].argmax(1).numpy()
    share = pred.reshape(len(HEADINGS), -1).mean(1)
    pub = np.array([published[(pano, h)] for h in HEADINGS])
    assert np.abs(share - pub).max() < 1e-3, f"mask does not reproduce the published GVI for {pano}"
    strip = Image.new("RGB", (view_px * 4, view_px))
    mask = np.zeros((view_px, view_px * 4, 4), np.uint8)
    for k, (im, pm) in enumerate(zip(imgs, pred, strict=True)):
        strip.paste(im.resize((view_px, view_px), Image.LANCZOS), (k * view_px, 0))
        m = np.asarray(Image.fromarray((pm * 255).astype(np.uint8)).resize((view_px, view_px), Image.NEAREST)) > 127
        mask[:, k * view_px : (k + 1) * view_px][m] = (57, 255, 20, 255)  # bright green; the page sets its opacity
    return strip, mask, share


def export_street_audits(p, a, out, per_group=2, view_px=320):
    """A few street-level panoramas with the champion model's vegetation mask.

    The panoramas in STREET_AUDIT_PANOS, or by default, for the most populous HH
    and LL cells (GVI clusters, two-sided p < 0.05), the cell's panorama closest to the
    cell's mean GVI. Their four views are run through the model again, and the
    predicted vegetation share of each view must match the published per-view GVI.
    Written as a JPEG strip (views at 0, 90, 180, 270 degrees, left to right) and a
    transparent PNG mask of the same size, so the page can toggle the mask. These
    are Google Street View images: the page credits them "© Google".
    """
    try:
        import torch
    except ImportError:
        log.warning("torch not installed: no streetscapes")
        return
    from PIL import Image

    from equitree.segmentation.models import load_for_inference

    C = json.loads((out / "cells.json").read_text())
    model, _ = load_for_inference(p.model("deeplabv3_mobilenetv3_best.pth"), dev=torch.device("cpu"))
    j = street_candidates(p, a, C)
    views = pd.read_parquet(p.gvi_views).set_index(["pano_id", "heading"]).gvi
    sdir = out / "streets"
    sdir.mkdir(exist_ok=True)
    for f in sdir.iterdir():
        f.unlink()
    groups = {}
    for key in ("HH", "LL"):
        idx = [i for i in range(C["n"]) if C["c_gvi_two_sided"][i] == CLUSTER_CODE[key]]
        if STREET_AUDIT_PANOS:
            pinned = j.set_index("pano_id")
            rows = [pinned.loc[pid] for pid in STREET_AUDIT_PANOS.get(key, [])]
            assert all(rw.cluster == key for rw in rows), f"a pinned {key} panorama is not in a {key} cell"
            rows = [rw.rename(pid) for rw, pid in zip(rows, STREET_AUDIT_PANOS.get(key, []), strict=True)]
        else:
            rows = []
            for i in sorted(idx, key=lambda i: -C["pop"][i]):
                cand = j[j.i == i]
                if not cand.empty:
                    rw = cand.iloc[(cand.gvi_mean - C["gvi"][i]).abs().argsort().iloc[0]]
                    rows.append(rw.rename(rw.pano_id))
                if len(rows) == per_group:
                    break
        examples = []
        for row in rows:
            i, stem = int(row.i), row.name
            strip, mask, share = street_strip(model, p, stem, views, view_px)
            strip.save(sdir / f"{stem}.jpg", quality=72, optimize=True, progressive=True)
            Image.fromarray(mask, "RGBA").quantize(2, method=Image.Quantize.FASTOCTREE).save(sdir / f"{stem}_mask.png", optimize=True)
            y, mo = (int(x) for x in row.capture_date.split("-"))
            examples.append({
                "i": i, "pano": stem, "jpg": f"data/streets/{stem}.jpg", "mask": f"data/streets/{stem}_mask.png",
                "lat": r(row.pano_lat, 6), "lng": r(row.pano_lng, 6), "year": y, "month": mo,
                "gvi": r(row.gvi_mean), "gvi_views": [r(x) for x in share], "n_panos_cell": int((j.i == i).sum()),
            })
        groups[key] = {"n": len(idx), "examples": examples}
    write({"metric": "gvi", "seed": STREET_AUDIT_SEED if STREET_AUDIT_PANOS else None, "groups": groups}, out / "audits.json")
    log.info("wrote %d street audits (%.0f KB)", sum(1 for _ in sdir.glob("*.jpg")), sum(f.stat().st_size for f in sdir.iterdir()) / 1024)


# ---- scale-out -----------------------------------------------------------------------


def export_scale(p, res, out):
    """Metro Manila cities on the same H3 r9 grid, with WorldPop totals and each city's cells."""
    import rasterio
    from rasterio.mask import mask as rmask
    from shapely.geometry import mapping

    cities = gpd.read_file(p.data / "interim/metro_manila/cities.geojson").to_crs("EPSG:4326")
    rows = []
    with rasterio.open(p.worldpop) as src:
        for _, c in cities.iterrows():
            cells = h3.geo_to_cells(mapping(c.geometry), 9) if c.geometry.geom_type == "Polygon" else set().union(
                *[h3.geo_to_cells(mapping(g), 9) for g in c.geometry.geoms]
            )
            arr, _ = rmask(src, [c.geometry], crop=True, nodata=src.nodata, filled=True)
            v = arr[0]
            pop = float(v[(v != src.nodata) & (v > 0)].sum())
            area = float(gpd.GeoSeries([c.geometry], crs="EPSG:4326").to_crs("EPSG:32651").area.iloc[0] / 1e6)
            name = c.VARNAME_2.split(",")[0].split("|")[0] if c.VARNAME_2 not in ("NA", None) else c.NAME_2
            name = {"CityofManila": "Manila"}.get(name, name)
            rows.append({
                "name": prettify(name), "cells": len(cells), "area_km2": r(area, 1), "pop": r(pop, 0),
                "h3": sorted(h3.compact_cells(cells)),  # the page uncompacts to resolution 9 and draws the hexagons
            })
    rows.sort(key=lambda x: -x["cells"])
    qc = next(x for x in rows if x["name"] == "Quezon City")
    grid_cells = len(gpd.read_parquet(p.interim / "h3_cells_all.parquet"))  # pilot grid (PSA boundary)
    tot = {k: sum(x[k] for x in rows) for k in ("cells", "area_km2", "pop")}
    write(
        {
            "cities": rows,
            "total": tot,
            "pilot": {
                "views_per_grid_cell": res["svi"]["n_views"] / grid_cells,
                "grid_cells": grid_cells,
                "gadm_cells": qc["cells"],
                "inference_minutes": 15,
                "views": res["svi"]["n_views"],
            },
        },
        out / "scale.json",
    )


def prettify(s):
    import re

    s = re.sub(r"(?<=[a-zñ])(?=[A-Z])", " ", s).replace("City", "").strip()
    return {"Quezon": "Quezon City", "Kalookan": "Caloocan", "Pasay": "Pasay", "Las Piñas": "Las Piñas"}.get(s, s)


# ---- architecture --------------------------------------------------------------------


def export_architecture(p, out):
    """DeepLabV3 + MobileNetV3-Large, traced at the training input size (640 x 640)."""
    try:
        import torch
        from torch import nn
    except ImportError:
        log.warning("torch not installed: keeping the existing architecture.json")
        return
    from equitree.segmentation.models import load_for_inference

    model, ckpt = load_for_inference(p.model("deeplabv3_mobilenetv3_best.pth"), dev=torch.device("cpu"))
    size = int(ckpt["config"].get("img_size", 640))
    bb, head = model.backbone, model.classifier
    shapes = {}

    def hook(name):
        def f(_m, i, o):
            shapes[name] = (list(i[0].shape[1:]), list(o.shape[1:]))

        return f

    hs = [mod.register_forward_hook(hook(n)) for n, mod in bb.named_children()]
    aspp = head[0]
    hs += [m.register_forward_hook(hook(f"aspp{k}")) for k, m in enumerate(aspp.convs)]
    hs.append(aspp.project.register_forward_hook(hook("project")))
    hs.append(head[1].register_forward_hook(hook("head_conv")))
    hs.append(head[4].register_forward_hook(hook("classifier")))
    with torch.no_grad():
        y = model(torch.zeros(1, 3, size, size))["out"]
    for h_ in hs:
        h_.remove()

    def chw(s):  # torch C,H,W -> H,W,C
        return [s[1], s[2], s[0]]

    def nparams(m):
        return int(sum(t.numel() for t in m.parameters()))

    layers = []
    for name, mod in bb.named_children():
        i, o = shapes[name]
        convs = [m for m in mod.modules() if isinstance(m, nn.Conv2d)]
        if name == "0" or name == str(len(bb) - 1):
            c = convs[0]
            act = type([m for m in mod.modules() if isinstance(m, (nn.Hardswish, nn.ReLU))][0]).__name__
            layers.append(
                {
                    "name": "stem" if name == "0" else "last",
                    "type": "conv",
                    "label": "Stem convolution" if name == "0" else "Final 1×1 convolution",
                    "k": c.kernel_size[0],
                    "s": c.stride[0],
                    "act": "HS" if act == "Hardswish" else "RE",
                    "in": chw(i),
                    "out": chw(o),
                    "params": nparams(mod),
                }
            )
            continue
        dw = [c for c in convs if c.groups > 1][0]
        has_se = any(type(m).__name__ == "SqueezeExcitation" for m in mod.modules())
        act = "HS" if any(isinstance(m, nn.Hardswish) for m in mod.modules()) else "RE"
        layers.append(
            {
                "name": f"b{name}",
                "type": "bneck",
                "label": f"Bottleneck {name}",
                "k": dw.kernel_size[0],
                "s": dw.stride[0],
                "dil": dw.dilation[0],
                "exp": dw.in_channels,
                "se": has_se,
                "act": act,
                "res": bool(getattr(mod, "use_res_connect", False)),
                "in": chw(i),
                "out": chw(o),
                "params": nparams(mod),
            }
        )

    feat = shapes[str(len(bb) - 1)][1]  # C,H,W of the backbone output
    hw = feat[1]

    def valid_taps(rate):
        """Mean share of a 3x3 atrous filter's 9 taps that land inside the map."""
        idx = np.arange(hw)
        ok = np.stack([((idx + o * rate) >= 0) & ((idx + o * rate) < hw) for o in (-1, 0, 1)])  # 3 x hw
        per_axis = ok.sum(0)  # taps inside, per position, along one axis
        return float(np.mean(np.outer(per_axis, per_axis)) / 9)

    branches = []
    for k, m in enumerate(aspp.convs):
        conv = [c for c in m.modules() if isinstance(c, nn.Conv2d)][0]
        kind = "pool" if type(m).__name__ == "ASPPPooling" else ("1x1" if conv.kernel_size[0] == 1 else "atrous")
        rate = conv.dilation[0] if kind == "atrous" else None
        branches.append(
            {
                "kind": kind,
                "k": conv.kernel_size[0],
                "rate": rate,
                "filters": conv.out_channels,
                "out": chw(shapes[f"aspp{k}"][1]),
                "params": nparams(m),
                "valid": r(valid_taps(rate), 4) if rate else None,
                "span": (2 * rate + 1) if rate else None,
            }
        )
    arch = {
        "input": [size, size, 3],
        "backbone": layers,
        "aspp": branches,
        "project": {"in": chw(shapes["project"][0]), "out": chw(shapes["project"][1]), "params": nparams(aspp.project), "dropout": 0.5},
        "head_conv": {"out": chw(shapes["head_conv"][1]), "params": nparams(head[1]) + nparams(head[2])},
        "classifier": {"out": chw(shapes["classifier"][1]), "params": nparams(head[4])},
        "output": [int(y.shape[2]), int(y.shape[3]), int(y.shape[1])],
        "output_stride": size // hw,
        "params": nparams(model),
        "params_backbone": nparams(bb),
        "params_head": nparams(head),
        "params_aux_training": int(sum(t.numel() for k, t in ckpt["model_state_dict"].items() if k.startswith("aux_classifier") and "running" not in k and "num_batches" not in k)),
    }
    write(arch, out / "architecture.json", compact=False)


# ---- summary -------------------------------------------------------------------------


def user_photosphere_check(p, a, ana):
    """How the published street-level result changes without user photo spheres.

    The analysis keeps them (as published). This drops them, recomputes each cell's
    GVI from Google's own panoramas, keeps cells that still have ``min_gvi_panos``,
    and recomputes the city CI with the wealth ranking unchanged.
    """
    g = pd.read_parquet(p.gvi_panos)
    g = g[g.pano_lng <= a.max_pano_lng]
    user = is_user_photosphere(g.pano_id)
    pano_h3 = pd.read_parquet(p.pano_h3)
    touched = set(pano_h3.merge(g.loc[user, ["pano_id"]], on="pano_id").h3_uid)
    clean = gvi_per_cell(g[~user], pano_h3)[["h3_uid", "gvi_mean", "gvi_count"]]
    c = ana[["h3_uid", "pop_sum", "wealth_index"]].merge(clean, on="h3_uid", how="inner")
    c = c[c.gvi_count >= a.min_gvi_panos]
    return {
        "n_panos": int(user.sum()),
        "n_panos_google": int((~user).sum()),
        "n_cells_with_any": int(ana.h3_uid.isin(touched).sum()),
        "n_cells_kept": int(len(c)),
        "ci_gvi_without": ci_covariance(c.gvi_mean, c.pop_sum, c.wealth_index),
    }


HEADINGS = (0, 90, 180, 270)


def views_check(p, a, ana, draws=200, seed=0):
    """How the street-level result depends on the number of views and panoramas.

    Each panorama has four views; the published GVI pools all four. Here every
    subset of headings is used instead (the same subset for every panorama), and
    separately each cell keeps only ``m`` of its panoramas, drawn at random. Cell
    membership, population weights and the wealth ranking stay as published, so
    any change comes from the greenery estimate alone.
    """
    g = pd.read_parquet(p.gvi_panos)
    g = g[g.pano_lng <= a.max_pano_lng].reset_index(drop=True)
    V = g[[f"gvi_view_{h}" for h in HEADINGS]].to_numpy()
    full = V.mean(1)  # equal pixels per view, so pooling = mean
    j = pd.read_parquet(p.pano_h3)[["pano_id", "h3_uid"]].merge(g[["pano_id"]].assign(row=np.arange(len(g))), on="pano_id")
    j = j[j.h3_uid.isin(ana.h3_uid)].sort_values(["h3_uid", "row"]).reset_index(drop=True)
    code = pd.Categorical(j.h3_uid, categories=ana.h3_uid).codes
    w, rank = ana.pop_sum.to_numpy(), ana.wealth_index.to_numpy()
    n_cells = len(ana)

    def cells(pano_gvi, keep=None):
        k = np.ones(len(j), bool) if keep is None else keep
        s = np.bincount(code[k], pano_gvi[j.row.to_numpy()[k]], n_cells)
        return s / np.bincount(code[k], minlength=n_cells)

    c4 = cells(full)
    assert np.allclose(c4, ana.gvi_mean), "cell GVI does not reproduce the analysis table"

    def score(cg):
        e = np.abs(cg - c4)
        return {"err_med": float(np.median(e)), "err_p90": float(np.quantile(e, 0.9)), "rho": float(spearmanr(cg, c4)[0]), "ci": ci_covariance(cg, w, rank)}

    subsets = []
    for n in range(1, 5):
        for sub in itertools.combinations(range(4), n):
            pg = V[:, sub].mean(1)
            pe = np.abs(pg - full)
            subsets.append({"h": [HEADINGS[k] for k in sub], "pano_err_med": float(np.median(pe)), "pano_err_p90": float(np.quantile(pe, 0.9))} | score(cells(pg)))

    # views per panorama x panoramas per cell: random heading subset and random m panoramas per draw
    rng = np.random.default_rng(seed)
    first = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(code)]))
    grid = []
    for m in (1, 2, 3):
        for n in range(1, 5):
            rows = []
            for _ in range(draws):
                sub = rng.choice(4, n, replace=False)
                key = rng.random(len(j))
                order = np.lexsort((key, code))  # random order within each cell
                pos = np.empty(len(j), int)
                pos[order] = np.arange(len(j)) - start[order]
                rows.append(score(cells(V[:, sub].mean(1), keep=pos < m)))
            df = pd.DataFrame(rows)
            grid.append({"m": m, "n": n, "err_med": float(df.err_med.median()), "rho": float(df.rho.median()),
                         "ci_lo": float(df.ci.quantile(0.05)), "ci_hi": float(df.ci.quantile(0.95))})
    for n in range(1, 5):
        s = [x for x in subsets if len(x["h"]) == n]
        grid.append({"m": None, "n": n, "err_med": float(np.mean([x["err_med"] for x in s])), "rho": float(np.mean([x["rho"] for x in s])),
                     "ci_lo": min(x["ci"] for x in s), "ci_hi": max(x["ci"] for x in s)})

    within = V.var(1, ddof=1).mean()
    return {
        "headings": list(HEADINGS),
        "n_panos": len(g),
        "sd_within_pano": float(np.sqrt(within)),
        "sd_between_pano": float(full.std(ddof=1)),
        "panos_per_cell": {"min": int(np.bincount(code).min()), "median": float(np.median(np.bincount(code))), "max": int(np.bincount(code).max())},
        "draws": draws,
        "subsets": subsets,
        "grid": grid,
    }


def training_history(p, seg, arch="deeplabv3_mobilenetv3"):
    """Per-epoch learning curves of the champion, kept beside its checkpoint (from its W&B run)."""
    f = p.model(f"{arch}.history.json")
    if not f.exists():
        log.warning("no %s: the page shows no learning curves", f.name)
        return None
    h = json.loads(f.read_text())
    best = max(h["epochs"], key=lambda e: e["val_mIoU"])
    assert best["epoch"] == seg[arch]["best_epoch"] and abs(best["val_mIoU"] - seg[arch]["best_val_miou"]) < 1e-4, "history does not match the checkpoint"
    return h


def export_summary(p, cfg, res, ana, lisa_counts, n_lisa, ndvi_img, out):
    a = cfg.analysis
    w = ana.pop_sum.to_numpy()
    rob = {
        "ci_covariance": {m: ci_covariance(ana[f"{m}_mean"], w, ana.wealth_index) for m in ("ndvi", "gvi")},
        "gini": {m: gini(ana[f"{m}_mean"], w) for m in ("ndvi", "gvi")},
        "mean_popw": {m: float((ana[f"{m}_mean"] * w).sum() / w.sum()) for m in ("ndvi", "gvi")},
        "bootstrap_cells": bootstrap_ci(ana, n=2000, seed=0),
        "bootstrap_barangays": bootstrap_ci(ana, n=2000, seed=0, cluster="barangay_code"),
        "rank_sensitivity": rank_sensitivity(ana),
        "lisa_counts": lisa_counts,
        "lisa_n": n_lisa,
        "corr": {
            "ntl_bd": float(np.corrcoef(ana.ntl_log, ana.building_density)[0, 1]),
            "ndvi_bd": float(np.corrcoef(ana.ndvi_mean, ana.building_density)[0, 1]),
            "ndvi_ntl": float(np.corrcoef(ana.ndvi_mean, ana.ntl_log)[0, 1]),
            "gvi_bd": float(np.corrcoef(ana.gvi_mean, ana.building_density)[0, 1]),
            "gvi_ntl": float(np.corrcoef(ana.gvi_mean, ana.ntl_log)[0, 1]),
            "ndvi_gvi": float(np.corrcoef(ana.ndvi_mean, ana.gvi_mean)[0, 1]),
        },
    }
    rob["erreygers"] = {
        "ndvi": erreygers(res["rq1"]["city"]["ci_ndvi"], rob["mean_popw"]["ndvi"], -1, 1),
        "gvi": erreygers(res["rq1"]["city"]["ci_gvi"], rob["mean_popw"]["gvi"], 0, 1),
    }

    # how the label split relates to the grid (panorama-disjoint, not cell-disjoint)
    split = pd.read_csv(p.label_split)
    pano_h3 = pd.read_parquet(p.pano_h3)[["pano_id", "h3_uid"]]
    sm = split.merge(pano_h3, on="pano_id", how="left")
    tr, te = set(sm[sm.ML_split == "train"].h3_uid.dropna()), set(sm[sm.ML_split == "test"].h3_uid.dropna())
    labels = json.loads((p.tables / "label_summary.json").read_text())
    labels["test_cells"], labels["test_cells_shared_with_train"] = len(te), len(te & tr)

    seg = {
        m["name"]: {
            "family": m["family"],
            "description": m["description"],
            "test": {k: m["test_metrics"][k] for k in ("miou", "dice", "precision", "recall", "iou_per_class", "dice_per_class")},
            "best_epoch": m["best_epoch"],
            "best_val_miou": m["config"].get("best_val_miou"),
            "n_train": m["n_train"],
            "n_val": m["n_val"],
            "n_test": m["n_test"],
        }
        for m in res["segmentation"]
    }
    brgy_eligible = res["rq1"]["barangays"]
    # The barangay CIs count a cell in every barangay it intersects (scripts/15); the
    # page draws barangay curves from these members, not from the display barangay.
    cell_pos = {h: i for i, h in enumerate(json.loads((out / "cells.json").read_text())["h3"])}
    members = barangay_membership(gpd.read_file(p.barangay_bounds), gpd.read_parquet(p.h3_cells))
    members = members[members.h3_uid.isin(ana.h3_uid)]
    member_idx = {code: sorted(cell_pos[h] for h in g.h3_uid.unique()) for code, g in members.groupby("barangay_code")}
    rob["user_photospheres"] = user_photosphere_check(p, a, ana)
    rob["views"] = views_check(p, a, ana)
    summary = {
        "city": {"code": res["city_code"], "name": res["city_name"], "h3_resolution": res["h3_resolution"]},
        "n_cells": res["n_cells"],
        "population": res["population"],
        "filters": res["filters"] | {"cells_city": len(gpd.read_parquet(p.interim / "h3_cells_all.parquet"))},
        "n_barangays_city": None,
        "svi": res["svi"],
        "labels": labels,
        "segmentation": seg,
        "training": training_history(p, seg),
        "wealth": res["wealth"],
        "rq1": {k: v for k, v in res["rq1"].items() if k != "barangays"},
        "rq1_barangays": [
            {k: b[k] for k in ("code", "name", "n_cells", "population", "ci_ndvi", "ci_gvi", "median_ndvi", "median_gvi")} | {"cells": member_idx[b["code"]]}
            for b in brgy_eligible
        ],
        "rq2": res["rq2"],
        "robustness": rob,
        "ndvi_image": ndvi_img,
        "config": {
            "ndvi_year": cfg.ndvi.year,
            "ntl_year": cfg.nightlights.year,
            "scl_keep": list(cfg.ndvi.scl_keep),
            "lisa_alpha": a.lisa_alpha,
            "lisa_permutations": a.lisa_permutations,
            "lisa_permutations_fdr": 9999,
            "min_gvi_panos": a.min_gvi_panos,
            "min_cells_per_barangay": a.min_cells_per_barangay,
        },
    }
    summary["n_barangays_city"] = int(len(gpd.read_file(p.barangay_bounds)))
    write(summary, out / "summary.json", compact=False)


def main() -> None:
    cfg, args = script_args(__doc__)
    p, a = cfg.paths, cfg.analysis
    out = p.root / "site" / "data"
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads(p.results_json.read_text())

    ana, bcodes, brgy, lisa_counts, n_lisa = export_cells(p, a, out)
    export_panos(p, a, out)
    export_bounds(p, res, brgy, bcodes, out)
    ndvi_img = export_ndvi_png(p, cfg, out)
    export_street_audits(p, a, out)
    export_scale(p, res, out)
    export_architecture(p, out)
    export_summary(p, cfg, res, ana, lisa_counts, n_lisa, ndvi_img, out)


if __name__ == "__main__":
    main()
