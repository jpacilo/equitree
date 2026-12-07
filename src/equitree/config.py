"""Pipeline configuration.

A single YAML file (``configs/<city>.yaml``) drives every numbered script. It is
validated by :class:`Settings` so a typo or an out-of-range value fails fast
instead of half-way through a multi-hour run. Replaces the Hydra config of the
seed project.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "quezon_city.yaml"

CRS_WGS84 = "EPSG:4326"
CRS_METRIC = "EPSG:3857"  # web-mercator, used for area / distance work (as in seed)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StudyArea(_Frozen):
    city_code: str = Field(pattern=r"^PH\d{7}$", description="PSGC ADM3 p-code, e.g. PH1307404")
    city_name: str
    h3_resolution: int = Field(9, ge=0, le=15)


class BuildingsConfig(_Frozen):
    # cells with no building at or above this confidence are dropped from the study grid
    grid_filter_min_confidence: float = Field(0.90, ge=0, le=1)
    # building density (wealth proxy input) uses every footprint (see docs/methodology.md)
    density_min_confidence: float = Field(0.0, ge=0, le=1)


class RasterConfig(_Frozen):
    year: int = Field(ge=2012, le=2100)
    scale_m: int = Field(gt=0, description="export resolution in metres")


class NDVIConfig(RasterConfig):
    vegetation_threshold: float = Field(0.35, ge=-1, le=1)
    # Sentinel-2 SCL classes kept before compositing: 4 vegetation, 5 bare soils,
    # 7 unclassified. The first run's (5, 6, 8) was one off and dropped vegetation.
    scl_keep: tuple[int, ...] = (4, 5, 7)


class SVIConfig(_Frozen):
    min_interpoint_distance_m: float = Field(100, gt=0)
    max_samples: int = Field(9000, gt=0)
    sampling_seed: int = 2025
    headings: tuple[int, ...] = (0, 90, 180, 270)
    image_size: str = Field("640x640", pattern=r"^\d+x\d+$")
    fov: int = Field(90, gt=0, le=120)
    pitch: int = Field(0, ge=-90, le=90)
    timeout_s: int = 15
    retries: int = 3
    max_workers: int = 4

    @field_validator("headings")
    @classmethod
    def _headings_in_range(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 0 <= h < 360 for h in v):
            raise ValueError("headings must be within [0, 360)")
        return v


class LabelSplitConfig(_Frozen):
    label_frac: float = Field(0.05, gt=0, le=1)
    candidate_seed: int = 51
    test_frac: float = Field(0.20, gt=0, lt=1)
    split_seed: int = 42


class SegmentationConfig(_Frozen):
    arch: Literal["deeplabv3_mobilenetv3", "fcn_resnet50"] = "deeplabv3_mobilenetv3"
    num_classes: int = 2
    img_size: int = 640
    batch_size: int = 16
    accumulation_steps: int = 1
    num_epochs: int = 12
    learning_rate: float = 1e-3
    val_split: float = 0.2
    early_stopping_patience: int = 3
    seed: int = 42
    checkpoint: str = "deeplabv3_mobilenetv3_best.pth"
    inference_batch_size: int = 16


class AnalysisConfig(_Frozen):
    min_population: float = Field(0.0, ge=0, description="keep cells with pop_sum > this")
    min_gvi_panos: int = Field(3, ge=1, description="keep cells with at least N panoramas")
    min_cells_per_barangay: int = Field(10, ge=1)
    max_pano_lng: float = 123.0  # drops a single geocoding outlier outside Luzon
    pca_random_state: int = 0
    lisa_alpha: float = Field(0.05, gt=0, lt=1)
    lisa_permutations: int = Field(999, ge=99)
    lisa_seed: int = 42
    lisa_k_ring: int = Field(1, ge=1)


class Settings(_Frozen):
    study_area: StudyArea
    buildings: BuildingsConfig = BuildingsConfig()
    nightlights: RasterConfig
    ndvi: NDVIConfig
    svi: SVIConfig = SVIConfig()
    label_split: LabelSplitConfig = LabelSplitConfig()
    segmentation: SegmentationConfig = SegmentationConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    root: Path = PROJECT_ROOT

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG) -> Settings:
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))

    @cached_property
    def paths(self) -> Paths:
        return Paths(self.root, self.study_area.city_code)


class Paths:
    """Every file the pipeline reads or writes, in one place.

    data/raw        immutable inputs (downloads, human labels, frozen samples)
    data/interim    per-city derived layers (H3 features, predictions, ...)
    data/processed  the analysis-ready table
    models/         trained checkpoints + model cards
    reports/        tables, figures, results.json
    """

    def __init__(self, root: Path, city_code: str):
        self.root = root
        self.city = city_code
        self.data = root / "data"
        self.raw = self.data / "raw"
        self.interim = self.data / "interim" / city_code
        self.processed = self.data / "processed" / city_code
        self.models = root / "models"
        self.reports = root / "reports" / city_code
        self.figures = self.reports / "figures"
        self.tables = self.reports / "tables"

    # ---- raw inputs ---------------------------------------------------------------
    @property
    def admin_adm3(self) -> Path:
        return self.raw / "boundaries/hdx/phl_admbnda_adm3_psa_namria_20231106.shp"

    @property
    def admin_adm4(self) -> Path:
        return self.raw / "boundaries/hdx/phl_admbnda_adm4_psa_namria_20231106.shp"

    @property
    def gadm_adm2(self) -> Path:
        return self.raw / "boundaries/gadm/gadm41_PHL_2.json.zip"

    @property
    def buildings_csv(self) -> Path:
        return self.raw / "buildings/339_buildings.csv.gz"

    @property
    def worldpop(self) -> Path:
        return self.raw / "population/worldpop_50048.tif"

    def ndvi_tif(self, year: int) -> Path:
        return self.raw / f"gee/{self.city}/s2_ndvi_{year}.tif"

    def ntl_tif(self, year: int) -> Path:
        return self.raw / f"gee/{self.city}/viirs_ntl_{year}.tif"

    @property
    def street_graph(self) -> Path:
        return self.raw / f"osm/{self.city}/drive.graphml"

    @property
    def svi_sites(self) -> Path:
        return self.raw / f"svi/{self.city}/svi_sites.parquet"

    @property
    def svi_metadata(self) -> Path:
        return self.raw / f"svi/{self.city}/svi_metadata.parquet"

    @property
    def svi_images(self) -> Path:
        return self.raw / f"streetview/{self.city}"

    @property
    def labels(self) -> Path:
        return self.raw / f"labels/{self.city}"

    @property
    def label_split(self) -> Path:
        return self.labels / "label_split.csv"

    # ---- interim ------------------------------------------------------------------
    @property
    def city_bounds(self) -> Path:
        return self.interim / "city_bounds.geojson"

    @property
    def barangay_bounds(self) -> Path:
        return self.interim / "barangay_bounds.geojson"

    @property
    def h3_cells_all(self) -> Path:
        return self.interim / "h3_cells_all.parquet"

    @property
    def h3_cells(self) -> Path:
        """Study grid: built-up, non-isolated cells."""
        return self.interim / "h3_cells.parquet"

    @property
    def buildings(self) -> Path:
        return self.interim / "buildings.parquet"

    @property
    def h3_buildings_conf(self) -> Path:
        """High-confidence building stats on the full grid (grid filter + label strata)."""
        return self.interim / "h3_buildings_highconf.parquet"

    @property
    def h3_buildings(self) -> Path:
        """Building density (all footprints) on the study grid."""
        return self.interim / "h3_buildings.parquet"

    @property
    def h3_nightlights(self) -> Path:
        return self.interim / "h3_nightlights.parquet"

    @property
    def h3_ndvi(self) -> Path:
        return self.interim / "h3_ndvi.parquet"

    @property
    def h3_population(self) -> Path:
        return self.interim / "h3_population.parquet"

    @property
    def pano_h3(self) -> Path:
        return self.interim / "pano_to_h3.parquet"

    @property
    def label_candidates(self) -> Path:
        return self.interim / "label_candidates.parquet"

    @property
    def gvi_views(self) -> Path:
        return self.interim / "gvi_view_predictions.parquet"

    @property
    def gvi_panos(self) -> Path:
        return self.interim / "gvi_pano.parquet"

    # ---- processed / reports ------------------------------------------------------
    @property
    def analysis_cells(self) -> Path:
        return self.processed / "analysis_cells.parquet"

    @property
    def barangay_ci(self) -> Path:
        return self.tables / "rq1_barangay_ci.csv"

    @property
    def lisa_cells(self) -> Path:
        return self.tables / "rq2_lisa_cells.parquet"

    @property
    def results_json(self) -> Path:
        return self.reports / "results.json"

    def model(self, name: str) -> Path:
        return self.models / name

    def ensure(self) -> Paths:
        for d in (self.interim, self.processed, self.models, self.figures, self.tables):
            d.mkdir(parents=True, exist_ok=True)
        return self
