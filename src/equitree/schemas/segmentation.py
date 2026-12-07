"""Schemas for the GVI segmentation models and their outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Split = Literal["train", "test"]


class LabelRecord(BaseModel):
    """A panorama selected for SAM-assisted labelling and its ML split."""

    pano_id: str
    pano_id_roboflow: str = Field(description="id as exported by Roboflow (some chars mangled)")
    svi_uid: str
    h3_uid: str
    stratum: str = Field(pattern=r"^NTL-[1-5]__BUILT-(low|high)$")
    ml_split: Split


class LabelSplitSummary(BaseModel):
    """One split of the labelled set, as found on disk."""

    split: Split
    n_panos: int = Field(ge=0)
    n_views: int = Field(ge=0, description="image/mask pairs")
    vegetation_share: float = Field(ge=0, le=1, description="share of mask pixels labelled vegetation")
    strata: dict[str, int] = Field(description="panoramas per wealth stratum")


class LabelDatasetSummary(BaseModel):
    """Audit of the labelled masks (scripts/10_check_labels.py)."""

    source: str = Field(description="e.g. roboflow:<workspace>/<project>/v<version> (<format>)")
    image_size: tuple[int, int] | None
    headings: tuple[int, ...]
    splits: list[LabelSplitSummary]
    labelled_candidates: int | None = Field(None, description="labelled panoramas drawn by step 09")
    problems: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class SegmentationMetrics(BaseModel):
    """Pixel-level metrics from a confusion matrix (macro-averaged over classes)."""

    miou: float = Field(ge=0, le=1)
    dice: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    iou_per_class: list[float]
    dice_per_class: list[float]
    loss: float | None = None

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


class ModelCard(BaseModel):
    """Training summary written next to every checkpoint / baseline."""

    model_config = ConfigDict(protected_namespaces=())

    name: str
    family: Literal["deep_learning", "classical_ml", "classical_cv"]
    description: str
    config: dict[str, Any]
    n_train: int
    n_val: int
    n_test: int
    best_epoch: int | None = None
    val_metrics: SegmentationMetrics | None = None
    test_metrics: SegmentationMetrics
    artifact: str | None = Field(None, description="path to checkpoint, relative to project root")
    created_at: datetime = Field(default_factory=datetime.now)
    tracking_url: str | None = None


class ViewPrediction(BaseModel):
    """Model output for one SVI image (pano x heading)."""

    pano_id: str
    heading: int
    gvi: float = Field(ge=0, le=1, description="share of pixels predicted as vegetation")
    veg_pixels: int = Field(ge=0)
    total_pixels: int = Field(gt=0)
    mean_veg_confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _consistent(self) -> ViewPrediction:
        if self.veg_pixels > self.total_pixels:
            raise ValueError("veg_pixels > total_pixels")
        return self


class PanoGVI(BaseModel):
    """Pixel-pooled GVI over all headings of a panorama."""

    pano_id: str
    svi_uid: str
    gvi_mean: float = Field(ge=0, le=1)
    gvi_view_0: float = Field(ge=0, le=1)
    gvi_view_90: float = Field(ge=0, le=1)
    gvi_view_180: float = Field(ge=0, le=1)
    gvi_view_270: float = Field(ge=0, le=1)
    n_views: int = Field(ge=1)
    capture_date: str | None
    pano_lat: float
    pano_lng: float
