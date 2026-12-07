import numpy as np
import pandas as pd
import pytest

from equitree.analysis.concentration import ci_result, concentration_index, exposure_shares


def _cells(green, pop=None):
    n = len(green)
    return pd.DataFrame(
        {
            "h3_uid": [f"c{i}" for i in range(n)],
            "wealth_index": np.arange(n, dtype=float),  # already poor -> rich
            "pop_sum": pop if pop is not None else np.ones(n),
            "ndvi_mean": green,
            "gvi_mean": green,
        }
    )


def test_equal_greenery_gives_zero():
    r = ci_result(_cells([0.3, 0.3, 0.3, 0.3]), "city", "X", "x")
    assert r.ci_ndvi == pytest.approx(0.0, abs=1e-12)
    assert r.pattern_ndvi == "equal"


def test_more_green_for_poor_is_negative():
    # cumulative shares (1/3, 2/3, 1) vs exposure (0.444, 0.778, 1) -> CI = -0.148
    r = ci_result(_cells([0.2, 0.15, 0.1]), "city", "X", "x")
    assert r.ci_gvi == pytest.approx(-0.1481, abs=1e-4)
    assert r.pattern_gvi == "pro-poor"


def test_ci_bounds_and_symmetry():
    x = np.array([0.5, 1.0])
    assert concentration_index(x, np.array([0.0, 1.0])) == pytest.approx(0.5)  # all to the richest half
    assert concentration_index(x, np.array([1.0, 1.0])) == pytest.approx(-0.5)  # all to the poorest half


def test_exposure_shares_sum():
    s = exposure_shares(_cells(np.linspace(0.5, 0.1, 10)), "ndvi")
    assert s.poorest_20 > 0.2 > s.richest_20
    assert 0 < s.richest_10 < s.richest_20 < s.poorest_40
