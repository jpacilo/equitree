"""Every number quoted in site/index.html, computed from site/data.

    python scripts/site_claims.py          # write the values into the page
    python scripts/site_claims.py --check  # exit 1 if the page disagrees with the data

The page marks each quoted number as <span data-claim="key">value</span> (or a
<dd>). tests/test_site.py runs --check, so the prose cannot drift from the
exported results.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
PAGE = ROOT / "site" / "index.html"
MINUS = "−"  # typographic minus, as in the prose


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def num(v, d=3, sign=False):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", MINUS)


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def interval(b, d=3):
    return f"{num(b['lo'], d)} to {num(b['hi'], d)}"


def compute():
    s, cells, bounds, scale, arch = load("summary"), load("cells"), load("bounds"), load("scale"), load("architecture")
    rq1, rq2, rob, svi, lab = s["rq1"], s["rq2"], s["robustness"], s["svi"], s["labels"]
    city, sh = rq1["city"], rq1["exposure_shares"]
    brgys = s["rq1_barangays"]
    c = {}

    # header and grid
    c["pop_m"] = f"{s['population'] / 1e6:.2f} million"
    c["n_cells"] = f"{s['n_cells']:,}"
    c["ci_ndvi"] = num(city["ci_ndvi"], 2)
    c["ci_gvi"] = num(city["ci_gvi"], 2)
    c["n_brgy_city"] = str(s["n_barangays_city"])
    c["cells_with_gvi"] = f"{s['filters']['cells_with_gvi_any']:,}"

    # greenery
    c["ndvi_year"] = str(s["config"]["ndvi_year"])
    c["ndvi_pixel_max"] = f"{s['ndvi_image']['pixel_max']:.2f}"
    c["n_views"] = f"{svi['n_views']:,}"
    c["n_sites"] = f"{svi['n_sites_sampled']:,}"
    c["n_panos"] = f"{svi['n_panos']:,}"
    ups = s["robustness"]["user_photospheres"]
    c["n_user_spheres"], c["n_panos_google"] = str(ups["n_panos"]), f"{ups['n_panos_google']:,}"
    c["n_sphere_cells"], c["n_cells_no_spheres"] = str(ups["n_cells_with_any"]), str(ups["n_cells_kept"])
    c["ci_gvi_no_spheres"], c["ci_gvi_4"] = num(ups["ci_gvi_without"], 4), num(city["ci_gvi"], 4)

    # views per panorama, panoramas per cell
    v = rob["views"]
    sub = {",".join(map(str, x["h"])): x for x in v["subsets"]}
    one = [x for x in v["subsets"] if len(x["h"]) == 1]
    opp = [sub["0,180"], sub["90,270"]]
    adj = [x for x in v["subsets"] if len(x["h"]) == 2 and x not in opp]
    grid = {(x["m"], x["n"]): x for x in v["grid"]}
    lohi = lambda xs, k, d: (num(min(x[k] for x in xs), d), num(max(x[k] for x in xs), d))
    c["v_n_panos"], c["v_draws"] = f"{v['n_panos']:,}", str(v["draws"])
    c["v_sd_within"], c["v_sd_between"] = num(v["sd_within_pano"]), num(v["sd_between_pano"])
    c["v_rho1_lo"], c["v_rho1_hi"] = lohi(one, "rho", 2)
    c["v_ci1_lo"], c["v_ci1_hi"] = lohi(one, "ci", 3)
    c["v_ci_sub_lo"], c["v_ci_sub_hi"] = lohi(v["subsets"], "ci", 3)
    c["v_ci_pub"] = num(sub["0,90,180,270"]["ci"], 3)
    c["v_rho2opp_lo"], c["v_rho2opp_hi"] = lohi(opp, "rho", 2)
    c["v_rho2adj_lo"], c["v_rho2adj_hi"] = lohi(adj, "rho", 2)
    for m, n in ((3, 1), (1, 3), (1, 4), (2, 4), (3, 4)):
        c[f"v_m{m}n{n}"] = num(grid[(m, n)]["rho"], 2)
    c["v_ci_all_lo"] = num(min(x["ci_lo"] for x in v["grid"]), 2)
    c["v_ci_all_hi"] = num(max(x["ci_hi"] for x in v["grid"]), 2)
    c["hit_rate"] = pct(svi["site_hit_rate"])
    c["min_panos"] = str(s["config"]["min_gvi_panos"])
    c["date_min"], c["date_max"] = svi["capture_date_min"], svi["capture_date_max"]
    c["share_2024"] = pct(svi["views_by_capture_year"]["2024"] / svi["n_views"], 0)
    tr, te = (next(x for x in lab["splits"] if x["split"] == k) for k in ("train", "test"))
    c["n_label_panos"] = str(lab["labelled_candidates"])
    c["n_label_views"] = str(tr["n_views"] + te["n_views"])
    c["n_train_panos"], c["n_train_views"] = str(tr["n_panos"]), str(tr["n_views"])
    c["n_test_panos"], c["n_test_views"] = str(te["n_panos"]), str(te["n_views"])
    c["test_cells"], c["test_cells_shared"] = str(lab["test_cells"]), str(lab["test_cells_shared_with_train"])
    champ = s["segmentation"]["deeplabv3_mobilenetv3"]
    c["val_miou"] = f"{champ['best_val_miou']:.3f}"
    c["test_miou"] = f"{champ['test']['miou']:.3f}"
    c["n_fit_views"], c["n_val_views"] = str(champ["n_train"]), str(champ["n_val"])
    T = s["training"]
    E = T["epochs"]
    best = max(E, key=lambda e: e["val_mIoU"])
    c["n_epochs"], c["best_epoch"] = str(len(E)), str(best["epoch"])
    c["val_miou_e1"] = f"{E[0]['val_mIoU']:.3f}"
    c["train_miou_last"] = f"{E[-1]['train_mIoU']:.3f}"
    c["miou_gap"] = f"{best['train_mIoU'] - best['val_mIoU']:.2f}"
    c["val_miou_dip"] = f"{min(e['val_mIoU'] for e in E[3:]):.3f}"
    c["params"] = f"{arch['params'] / 1e6:.1f} million"
    c["params_bb_share"] = pct(arch["params_backbone"] / arch["params"], 0)
    hw = arch["backbone"][-1]["out"]
    c["feat_hw"] = f"{hw[0]}×{hw[1]}"
    c["valid36"] = pct(next(b["valid"] for b in arch["aspp"] if b.get("rate") == 36), 0)

    # wealth
    c["r_ntl_bd"] = f"{rob['corr']['ntl_bd']:.3f}"
    c["evr"] = pct(s["wealth"]["explained_variance_ratio"][0])
    c["corr_ndvi_bd"] = num(rob["corr"]["ndvi_bd"], 2)
    c["corr_gvi_bd"] = num(rob["corr"]["gvi_bd"], 2)
    c["corr_ndvi_gvi"] = f"{rob['corr']['ndvi_gvi']:.2f}"

    # RQ1
    c["ci_ndvi_3"], c["ci_gvi_3"] = num(city["ci_ndvi"]), num(city["ci_gvi"])
    c["ci_ndvi_4"], c["ci_cov_ndvi_4"] = num(city["ci_ndvi"], 4), num(rob["ci_covariance"]["ndvi"], 4)
    for m in ("ndvi", "gvi"):
        c[f"share_p20_{m}"] = pct(sh[m]["poorest_20"])
        c[f"share_r20_{m}"] = pct(sh[m]["richest_20"])
        c[f"gini_{m}"] = f"{rob['gini'][m]:.3f}"
        c[f"ratio_{m}"] = f"{abs(city[f'ci_{m}']) / rob['gini'][m]:.2f}"
        c[f"err_{m}"] = num(rob["erreygers"][m])
        c[f"boot_{m}"] = interval(rob["bootstrap_cells"][m])
        c[f"bootb_{m}"] = interval(rob["bootstrap_barangays"][m])
        pr = [b for b in brgys if b[f"ci_{m}"] > 0]
        c[f"n_prorich_{m}"] = str(len(pr))
        c[f"pop_prorich_{m}"] = pct(sum(b["population"] for b in pr) / sum(b["population"] for b in brgys))
        c[f"share_prorich_{m}"] = pct(rq1["barangay_summary"][f"share_pro_rich_{m}"])
    c["n_brgy"] = str(rq1["barangay_summary"]["n_barangays"])
    c["min_cells_brgy"] = str(s["config"]["min_cells_per_barangay"])
    lo = min(brgys, key=lambda b: b["ci_gvi"])
    hi = max(brgys, key=lambda b: b["ci_gvi"])
    c["brgy_min_gvi"], c["brgy_min_gvi_name"] = num(lo["ci_gvi"], 2), lo["name"].split(" (")[0]
    c["brgy_max_gvi"], c["brgy_max_gvi_name"] = num(hi["ci_gvi"], 2, sign=True), hi["name"].split(" (")[0]
    rs = {x["rank_by"]: x for x in rob["rank_sensitivity"]}
    c["ci_ntl_gvi"] = num(rs["ntl_log"]["gvi"])
    c["ci_ntl_ndvi"] = num(rs["ntl_log"]["ndvi"])
    c["ci_bd_gvi"] = num(rs["building_density"]["gvi"])

    # RQ2
    c["n_isolates"] = str(rq2["ndvi"]["n_isolates"])
    c["n_lisa"] = str(rq2["ndvi"]["n_cells"])
    c["mean_nb"] = f"{rq2['ndvi']['mean_neighbors']:.2f}"
    c["moran_ndvi"], c["moran_gvi"] = num(rq2["ndvi"]["moran_bv_i"]), num(rq2["gvi"]["moran_bv_i"])
    cl = {m: {x["cluster"]: x for x in rq2[m]["clusters"]} for m in ("ndvi", "gvi")}
    # cluster maps on the page use two-sided p < 0.05
    ts = {m: rob["lisa_counts"][m]["two_sided"] for m in ("ndvi", "gvi")}
    c["hl_ndvi"], c["lh_ndvi"] = str(ts["ndvi"]["HL"]), str(ts["ndvi"]["LH"])
    c["ll_ndvi"], c["ll_gvi"] = str(ts["ndvi"]["LL"]), str(ts["gvi"]["LL"])
    c["hh_gvi"] = str(ts["gvi"]["HH"])
    lisa_i = [i for i in range(cells["n"]) if cells["lisa"][i]]
    tn, tg = cells["c_ndvi_two_sided"], cells["c_gvi_two_sided"]
    pop_l = sum(cells["pop"][i] for i in lisa_i)
    aud = load("audits")
    au = aud["groups"]
    c["audit_hh_shown"], c["audit_ll_shown"] = str(len(au["HH"]["examples"])), str(len(au["LL"]["examples"]))
    sd = aud["seed"]
    c["audit_seed"] = (f"seed {sd['HH']}" if sd["HH"] == sd["LL"] else f"seed {sd['HH']} for HH, {sd['LL']} for LL") if isinstance(sd, dict) else f"seed {sd}"
    c["pop_hl_ndvi"] = pct(sum(cells["pop"][i] for i in lisa_i if tn[i] == 4) / pop_l, 0)
    c["agree"] = pct(sum(tn[i] == tg[i] for i in lisa_i) / len(lisa_i))
    for m in ("ndvi", "gvi"):
        f = rob["lisa_counts"][m]["fdr"]
        c[f"fdr_{m}"] = str(sum(v for k, v in f.items() if k in ("HH", "LH", "LL", "HL")))
    up = next(i for i, b in enumerate(bounds["barangays"]) if b["name"].startswith("U.P."))
    c["lh_upcampus"] = str(sum(1 for b, k in zip(cells["brgy"], cells["c_ndvi_two_sided"], strict=True) if b == up and k == 2))

    # scale
    p = scale["pilot"]
    c["mm_cities"] = str(len(scale["cities"]))
    c["mm_cells"] = f"{scale['total']['cells']:,}"
    c["mm_pop"] = f"{scale['total']['pop'] / 1e6:.1f} million"
    c["views_per_cell"] = f"{p['views_per_grid_cell']:.0f}"
    views = scale["total"]["cells"] * p["views_per_grid_cell"]
    c["mm_views"] = f"{round(views, -3):,.0f}"
    c["mm_minutes"] = f"{round(p['inference_minutes'] * views / p['views'], -1):.0f}"
    c["qc_gadm_cells"] = f"{p['gadm_cells']:,}"
    return c


PATTERN = re.compile(r'(<(span|dd)\b[^>]*\bdata-claim="([a-z0-9_]+)"[^>]*>)(.*?)(</\2>)', re.S)


def apply(html, claims):
    missing = set()

    def sub(m):
        key = m.group(3)
        if key not in claims:
            missing.add(key)
            return m.group(0)
        return m.group(1) + claims[key] + m.group(5)

    return PATTERN.sub(sub, html), missing


def main(argv):
    claims = compute()
    before = PAGE.read_text()
    after, missing = apply(before, claims)
    if missing:
        print("no value for:", ", ".join(sorted(missing)))
        return 1
    if "--check" in argv:
        if before != after:
            changed = [(k, v) for (k, v) in claims.items() if f'data-claim="{k}"' in before and not re.search(rf'data-claim="{k}"[^>]*>{re.escape(v)}<', before)]
            print("index.html is out of date with site/data:", changed)
            return 1
        print(f"{len(claims)} claims match")
        return 0
    if before != after:
        PAGE.write_text(after)
        print("updated index.html")
    else:
        print("index.html already matches")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
