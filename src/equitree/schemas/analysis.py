"""Schemas for the statistical results (RQ1 concentration, RQ2 bivariate LISA).

:class:`StudyResults` is the single source of truth for every reported number. ``reports/<city>/results.json`` is a
serialized ``StudyResults``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from equitree.schemas.segmentation import ModelCard
from equitree.schemas.svi import SVICoverage

Metric = Literal["ndvi", "gvi"]
Cluster = Literal["HH", "HL", "LH", "LL", "N/S"]
CLUSTER_ORDER: tuple[Cluster, ...] = ("LL", "LH", "HL", "HH", "N/S")

CLUSTER_LABELS: dict[str, str] = {
    "HH": "green-privileged elites",
    "LL": "green-deprived poor",
    "LH": "green-adjacent poor",
    "HL": "green-deficient rich",
    "N/S": "not significant",
}


def ci_pattern(ci: float, tol: float = 1e-9) -> Literal["pro-poor", "pro-rich", "equal"]:
    if ci < -tol:
        return "pro-poor"
    if ci > tol:
        return "pro-rich"
    return "equal"


class WealthIndexSummary(BaseModel):
    """PCA wealth-intensity proxy (urban advantage, not household income)."""

    inputs: list[str]
    n_cells: int
    explained_variance_ratio: list[float]
    pc1_loadings: dict[str, float]
    corr_with_inputs: dict[str, float]
    min: float
    max: float
    quintile_edges: list[float] = Field(description="20/40/60/80th percentiles")


class ExposureShares(BaseModel):
    """Share of total population-weighted greenery received by wealth groups."""

    poorest_20: float
    poorest_40: float
    richest_20: float
    richest_10: float


class QuintileGreenery(BaseModel):
    quintile: int = Field(ge=1, le=5)
    n_cells: int
    population: float
    ndvi_mean: float
    gvi_mean: float
    ndvi_popw_mean: float
    gvi_popw_mean: float


class ConcentrationResult(BaseModel):
    scope: Literal["city", "barangay"]
    code: str
    name: str
    n_cells: int
    population: float
    ci_ndvi: float = Field(ge=-1, le=1)
    ci_gvi: float = Field(ge=-1, le=1)
    median_ndvi: float
    median_gvi: float

    @computed_field
    @property
    def pattern_ndvi(self) -> str:
        return ci_pattern(self.ci_ndvi)

    @computed_field
    @property
    def pattern_gvi(self) -> str:
        return ci_pattern(self.ci_gvi)


class BarangaySummary(BaseModel):
    n_barangays: int
    min_cells: int
    share_pro_rich_ndvi: float
    share_pro_rich_gvi: float
    ci_ndvi_range: tuple[float, float]
    ci_gvi_range: tuple[float, float]
    most_pro_poor_gvi: str
    most_pro_rich_gvi: str


class RQ1Results(BaseModel):
    city: ConcentrationResult
    exposure_shares: dict[Metric, ExposureShares]
    quintiles: list[QuintileGreenery]
    barangay_summary: BarangaySummary
    barangays: list[ConcentrationResult]


class LISAClusterSummary(BaseModel):
    cluster: Cluster
    n_cells: int
    pop_sum: float
    pop_share: float = Field(ge=0, le=1)


class LISAResult(BaseModel):
    metric: Metric
    x: str = "wealth_index"
    alpha: float
    permutations: int
    seed: int
    n_cells: int
    n_isolates: int
    mean_neighbors: float
    mean_local_i: float = Field(
        description="mean of local bivariate I's -- the 'Global Moran's I' reported in the Equitree project"
    )
    moran_bv_i: float = Field(description="esda Moran_BV global statistic (for reference)")
    moran_bv_p_sim: float
    clusters: list[LISAClusterSummary]

    def cluster(self, name: Cluster) -> LISAClusterSummary:
        return next(c for c in self.clusters if c.cluster == name)


class RQ2Results(BaseModel):
    ndvi: LISAResult
    gvi: LISAResult
    agreement_n: int
    agreement_rate: float = Field(ge=0, le=1)


class StudyResults(BaseModel):
    city_code: str
    city_name: str
    h3_resolution: int
    generated_at: datetime = Field(default_factory=datetime.now)
    n_cells: int
    population: float
    filters: dict[str, float | int]
    svi: SVICoverage | None = None
    segmentation: list[ModelCard] = []
    wealth: WealthIndexSummary
    rq1: RQ1Results
    rq2: RQ2Results
