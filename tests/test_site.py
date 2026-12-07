"""The static site in site/: its data agree with the pipeline, and its prose agrees with its data."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from equitree.analysis.concentration import concentration_index
from equitree.analysis.robustness import bh_reject, ci_covariance, erreygers, gini

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site" / "data"
RESULTS = ROOT / "reports" / "PH1307404" / "results.json"
CODES = {"N/S": 0, "HH": 1, "LH": 2, "LL": 3, "HL": 4}

needs_site = pytest.mark.skipif(not (SITE / "cells.json").exists(), reason="run scripts/18_export_site.py first")


def load(name):
    return json.loads((SITE / f"{name}.json").read_text())


# -- the inequality measures the page explains ------------------------------------------------


def _trapezoid_ci(h, w, rank):
    order = np.argsort(rank, kind="mergesort")
    h, w = np.asarray(h, float)[order], np.asarray(w, float)[order]
    p = np.concatenate([[0], np.cumsum(w) / w.sum()])
    c = np.concatenate([[0], np.cumsum(w * h) / (w * h).sum()])
    return concentration_index(p, c)


def test_covariance_form_equals_trapezoid():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(5, 200)
        h, w, r = rng.random(n), rng.random(n) + 0.1, rng.random(n)
        assert ci_covariance(h, w, r) == pytest.approx(_trapezoid_ci(h, w, r), abs=1e-12)


def test_ci_sign_and_reversal():
    h, w = np.array([0.4, 0.3, 0.2, 0.1]), np.ones(4)
    poor_first = np.arange(4)
    assert ci_covariance(h, w, poor_first) < 0  # greener where poorer
    assert ci_covariance(h, w, -poor_first) == pytest.approx(-ci_covariance(h, w, poor_first))
    assert ci_covariance(np.full(4, 0.3), w, poor_first) == pytest.approx(0, abs=1e-12)


def test_gini_known_values():
    assert gini(np.array([0.0, 1.0]), np.ones(2)) == pytest.approx(0.5)  # one of two holds everything
    assert gini(np.full(5, 0.2), np.ones(5)) == pytest.approx(0, abs=1e-12)
    rng = np.random.default_rng(1)
    h, w, r = rng.random(50), rng.random(50), rng.random(50)
    assert abs(ci_covariance(h, w, r)) <= gini(h, w) + 1e-12  # the Gini caps |CI|


def test_erreygers_scaling():
    assert erreygers(-0.2, 0.5, 0, 1) == pytest.approx(-0.4)


def test_bh_reject():
    p = np.array([0.5, 0.01, 0.03, 0.02])
    assert bh_reject(p, 0.05).tolist() == [False, True, True, True]
    assert not bh_reject(np.array([0.2, 0.3]), 0.05).any()


# -- the exported data agree with the pipeline's results ----------------------------------------


@needs_site
def test_export_matches_results():
    R, S, C = json.loads(RESULTS.read_text()), load("summary"), load("cells")
    assert S["rq1"]["city"] == R["rq1"]["city"]
    stage2 = [i for i in range(C["n"]) if C["stage"][i] == 2]
    assert len(stage2) == R["n_cells"] == S["n_cells"]
    assert sum(C["pop"][i] for i in stage2) == pytest.approx(R["population"], rel=1e-4)
    # the study run's (directed) labels are replayed and asserted in the export; the page shows two-sided ones
    for m in ("ndvi", "gvi"):
        for rule in ("two_sided", "fdr"):
            codes = C[f"c_{m}_{rule}"]
            for k, n in S["robustness"]["lisa_counts"][m][rule].items():
                if k in CODES:
                    assert sum(1 for c in codes if c == CODES[k]) == n, (m, rule, k)


@needs_site
def test_city_ci_recomputed_from_cells():
    S, C = load("summary"), load("cells")
    rows = [i for i in range(C["n"]) if C["stage"][i] == 2]
    w = np.array([C["pop"][i] for i in rows])
    rank = np.array([C["wealth"][i] for i in rows])
    for m in ("ndvi", "gvi"):
        h = np.array([C[m][i] for i in rows])
        assert ci_covariance(h, w, rank) == pytest.approx(S["rq1"]["city"][f"ci_{m}"], abs=5e-4)


@needs_site
def test_browser_lisa_formula_matches_esda():
    """The page recomputes I_i = (n-1)/n * z_x * mean(z_y of neighbours); it must agree with esda."""
    C = load("cells")
    lisa = [i for i in range(C["n"]) if C["lisa"][i]]
    n = len(lisa)
    for m in ("ndvi", "gvi"):
        for i in lisa:
            nb = C["nb"][i]
            lag = sum(C[f"z_{m}"][j] for j in nb) / len(nb)
            assert lag == pytest.approx(C[f"lag_{m}"][i], abs=1e-3)
            assert (n - 1) / n * C["zx"][i] * lag == pytest.approx(C[f"I_{m}"][i], abs=1e-3)


@needs_site
def test_neighbours_are_symmetric():
    C = load("cells")
    for i, nb in enumerate(C["nb"]):
        for j in nb:
            assert i in C["nb"][j]


@needs_site
def test_data_budget():
    total = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    assert total < 2_000_000, f"site/data is {total / 1e6:.1f} MB"


# -- the prose agrees with the data -------------------------------------------------------------


@needs_site
def test_every_claim_on_the_page():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "site_claims.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@needs_site
def test_map_hides_user_photospheres():
    """Panorama dots are Google's own panoramas; user photo spheres (CAoS… IDs) are hidden and counted."""
    P, ups = load("panos"), load("summary")["robustness"]["user_photospheres"]
    assert not any(i.startswith("CAoS") for i in P["id"])
    assert P["n"] == len(P["id"]) == ups["n_panos_google"]
    assert ups["n_panos"] + ups["n_panos_google"] == 4907  # every panorama with GVI, minus one outlier outside Luzon


@needs_site
def test_views_check():
    """Fewer views or panoramas: all four views reproduce the published result, and fewer never beat more."""
    S = load("summary")
    V = S["robustness"]["views"]
    full = next(s for s in V["subsets"] if len(s["h"]) == 4)
    assert full["ci"] == pytest.approx(S["rq1"]["city"]["ci_gvi"], abs=5e-4)
    assert full["rho"] == pytest.approx(1) and full["err_med"] == pytest.approx(0, abs=1e-12)
    assert len(V["subsets"]) == 15 and len(V["grid"]) == 16
    rho = {(g["m"], g["n"]): g["rho"] for g in V["grid"]}
    for m in (1, 2, 3, None):
        assert all(rho[(m, n)] < rho[(m, n + 1)] for n in (1, 2, 3)), m
    for n in (1, 2, 3, 4):
        assert rho[(1, n)] < rho[(2, n)] < rho[(3, n)] < rho[(None, n)], n
    assert all(g["ci_hi"] < 0 for g in V["grid"])  # the sign never flips


@needs_site
def test_barangay_members_reproduce_published_cis():
    """The page draws a barangay's curve from its exported members; they must give the published CI."""
    S, C = load("summary"), load("cells")
    for b in S["rq1_barangays"]:
        rows = b["cells"]
        assert len(rows) == b["n_cells"] and all(C["stage"][i] == 2 for i in rows), b["name"]
        w = np.array([C["pop"][i] for i in rows])
        rank = np.array([C["wealth"][i] for i in rows])
        for m in ("ndvi", "gvi"):
            h = np.array([C[m][i] for i in rows])
            assert ci_covariance(h, w, rank) == pytest.approx(b[f"ci_{m}"], abs=5e-4), (b["name"], m)


@needs_site
def test_street_audits():
    """Street audits: Google panoramas from HH and LL cells (GVI, two-sided), files present, nothing else hosted."""
    A, C, P = load("audits"), load("cells"), load("panos")
    ids = set(P["id"])
    shown = 0
    for key in ("HH", "LL"):
        G = A["groups"][key]
        assert G["n"] == sum(1 for c in C["c_gvi_two_sided"] if c == CODES[key])
        assert G["examples"], key
        for ex in G["examples"]:
            assert C["c_gvi_two_sided"][ex["i"]] == CODES[key]
            assert ex["pano"] in ids and not ex["pano"].startswith("CAoS")
            assert (ROOT / "site" / ex["jpg"]).exists() and (ROOT / "site" / ex["mask"]).exists()
            assert len(ex["gvi_views"]) == 4 and abs(sum(ex["gvi_views"]) / 4 - ex["gvi"]) < 1e-3
            shown += 1
    assert len(list((SITE / "streets").glob("*.jpg"))) == shown  # only the audit panoramas are hosted


@needs_site
def test_training_history_matches_the_checkpoint():
    """The learning curves are those of the run that produced the checkpoint used on the page."""
    S = load("summary")
    T, champ = S["training"], S["segmentation"]["deeplabv3_mobilenetv3"]
    best = max(T["epochs"], key=lambda e: e["val_mIoU"])
    assert best["epoch"] == champ["best_epoch"]
    assert best["val_mIoU"] == pytest.approx(champ["best_val_miou"], abs=1e-4)
    assert len(T["train_loss_step"]) == T["steps_per_epoch"] * len(T["epochs"])
