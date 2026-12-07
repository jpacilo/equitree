import pytest
from pydantic import ValidationError

from equitree.config import DEFAULT_CONFIG, Settings


def test_default_config_loads():
    s = Settings.from_yaml(DEFAULT_CONFIG)
    assert s.study_area.city_code == "PH1307404"
    assert s.paths.h3_cells.name == "h3_cells.parquet"


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text(DEFAULT_CONFIG.read_text().replace("h3_resolution: 9", "h3_resolution: 9\n  h3_res: 9"))
    with pytest.raises(ValidationError):
        Settings.from_yaml(bad)
