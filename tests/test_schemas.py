import datetime as dt

import pytest
from pydantic import ValidationError

from equitree.schemas import LabelRecord, PanoStatus, SVIView, image_filename, parse_image_filename


def test_svi_view_capture_month():
    v = SVIView(svi_uid="S-0001", pano_id="abc", heading=90, capture_date="2024-02", status=PanoStatus.OK)
    assert v.capture_month == dt.date(2024, 2, 1)
    assert v.image_file == "PANO__abc__h90.png"


@pytest.mark.parametrize("bad", ["2024-13", "24-02", "2024/02", "1999-01"])
def test_svi_view_rejects_bad_dates(bad):
    with pytest.raises(ValidationError):
        SVIView(svi_uid="S-0001", pano_id="a", heading=0, capture_date=bad, status="OK")


def test_ok_requires_pano():
    with pytest.raises(ValidationError):
        SVIView(svi_uid="S-0001", heading=0, status="OK")
    SVIView(svi_uid="S-0001", heading=0, status="ZERO_RESULTS")  # fine


def test_filename_roundtrip():
    pid = "-w_2dQ5JIcKDzhyKqkrgRA"
    assert parse_image_filename(image_filename(pid, 270)) == (pid, 270)


def test_label_stratum_pattern():
    LabelRecord(
        pano_id="a",
        pano_id_roboflow="a",
        svi_uid="S-1",
        h3_uid="x",
        stratum="NTL-3__BUILT-low",
        ml_split="test",
    )
    with pytest.raises(ValidationError):
        LabelRecord(
            pano_id="a",
            pano_id_roboflow="a",
            svi_uid="S-1",
            h3_uid="x",
            stratum="NTL-6__BUILT-mid",
            ml_split="test",
        )
