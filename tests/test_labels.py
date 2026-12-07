import numpy as np
import pandas as pd
import pytest
from PIL import Image

from equitree.segmentation.labels import RF_NAME, audit_labels, index_export, roboflow_id


@pytest.mark.parametrize(
    ("pano", "rf"),
    [
        ("CAoSFkNJSE0wb2dLRUlDQWdJRHE4OW1XVlE.", "CAoSFkNJSE0wb2dLRUlDQWdJRHE4OW1XVlE_"),
        ("66PMeSdkDa-I--odWsnAPA", "66PMeSdkDa-I-odWsnAPA"),
        ("-w_2dQ5JIcKDzhyKqkrgRA", "-w_2dQ5JIcKDzhyKqkrgRA"),
    ],
)
def test_roboflow_id(pano, rf):
    assert roboflow_id(pano) == rf


def test_roboflow_name():
    m = RF_NAME.match("PANO___ApBF_FpEP2AcwTCdP_TnQ__h270_png.rf.4124e7f65ae2c1c0f4b35cf09e1879b9_mask.png")
    assert (m["rf_id"], m["heading"], bool(m["mask"])) == ("_ApBF_FpEP2AcwTCdP_TnQ", "270", True)


def _write_view(d, rf_id, h, mask_value=1):
    d.mkdir(parents=True, exist_ok=True)
    stem = f"PANO__{rf_id}__h{h}_png.rf.{'ab' * 16}"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(d / f"{stem}.jpg")
    Image.fromarray(np.full((8, 8), mask_value, np.uint8)).save(d / f"{stem}_mask.png")


def _split(rows):
    return pd.DataFrame(
        [{"pano_id": p, "pano_id_roboflow": p, "stratum": "NTL-1__BUILT-low", "ML_split": s} for p, s in rows]
    )


def test_audit_ok_and_misplaced(tmp_path):
    for h in (0, 90):
        _write_view(tmp_path / "train", "a", h)
        _write_view(tmp_path / "test", "b", h, mask_value=0)
    ls = _split([("a", "train"), ("b", "test")])
    s = audit_labels(tmp_path, ls, (0, 90), "test")
    assert s.ok and [x.n_views for x in s.splits] == [2, 2]
    assert s.splits[0].vegetation_share == 1.0 and s.splits[1].vegetation_share == 0.0

    bad = audit_labels(tmp_path, _split([("a", "test"), ("b", "test")]), (0, 90), "test")
    assert not bad.ok and any("belong in ['test']" in p for p in bad.problems)


def test_audit_flags_missing_heading_and_bad_mask(tmp_path):
    _write_view(tmp_path / "train", "a", 0, mask_value=255)
    s = audit_labels(tmp_path, _split([("a", "train")]), (0, 90), "test")
    assert any("without all headings" in p for p in s.problems)
    assert any("not in {0, 1}" in p for p in s.problems)


def test_index_rejects_unpaired(tmp_path):
    _write_view(tmp_path / "x", "a", 0)
    next((tmp_path / "x").glob("*_mask.png")).unlink()
    with pytest.raises(ValueError, match="without image or mask"):
        index_export(tmp_path)
