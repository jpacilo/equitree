"""Street View Imagery (SVI) schemas.

One *site* is a sampled query point on the drive network. Google snaps it to the
nearest panorama (``pano_id``) and we fetch one image per heading, so a site
yields up to ``len(headings)`` *views*. Each view carries its capture date and
the request parameters so the dataset is auditable later (e.g. imagery recency
per barangay, or re-fetching an image with identical settings).
"""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

_IMG_RE = re.compile(r"^PANO__(?P<pano_id>.+)__h(?P<heading>\d+)\.png$")


def image_filename(pano_id: str, heading: int) -> str:
    """Canonical on-disk name of one SVI view (kept from the seed project)."""
    return f"PANO__{pano_id}__h{heading}.png"


def parse_image_filename(name: str) -> tuple[str, int]:
    m = _IMG_RE.match(name)
    if not m:
        raise ValueError(f"not an SVI image filename: {name!r}")
    return m["pano_id"], int(m["heading"])


class PanoStatus(StrEnum):
    """Google Street View metadata API statuses + local download outcomes."""

    OK = "OK"
    ZERO_RESULTS = "ZERO_RESULTS"
    NOT_FOUND = "NOT_FOUND"
    OVER_QUERY_LIMIT = "OVER_QUERY_LIMIT"
    REQUEST_DENIED = "REQUEST_DENIED"
    INVALID_REQUEST = "INVALID_REQUEST"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"
    REQUEST_FAILED = "REQUEST_FAILED"  # metadata call never succeeded (network / HTTP)
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"  # metadata OK but image fetch failed


class SVISite(BaseModel):
    """A sampled query point on the street network."""

    model_config = ConfigDict(frozen=True)

    svi_uid: str = Field(pattern=r"^S-\d{4,}$")
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)


class SVIRequest(BaseModel):
    """Static Street View API image parameters."""

    model_config = ConfigDict(frozen=True)

    size: str = Field("640x640", pattern=r"^\d+x\d+$")
    fov: int = Field(90, gt=0, le=120)
    pitch: int = Field(0, ge=-90, le=90)
    source: Literal["default", "outdoor"] = "default"


class SVIView(BaseModel):
    """One street view image: a (panorama, heading) pair plus its provenance."""

    model_config = ConfigDict(extra="ignore")

    svi_uid: str
    pano_id: str | None = None
    heading: int = Field(ge=0, lt=360)
    capture_date: str | None = Field(None, description="Google reports capture month only, as 'YYYY-MM'")
    pano_lat: float | None = Field(None, ge=-90, le=90)
    pano_lng: float | None = Field(None, ge=-180, le=180)
    status: PanoStatus
    error: str | None = None
    provider: Literal["google_street_view"] = "google_street_view"
    request: SVIRequest = SVIRequest()
    fetched_at: datetime | None = None

    @field_validator("capture_date")
    @classmethod
    def _yyyy_mm(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if not re.fullmatch(r"\d{4}-\d{2}", v):
            raise ValueError(f"capture_date must be 'YYYY-MM', got {v!r}")
        year, month = map(int, v.split("-"))
        if not 1 <= month <= 12 or not 2007 <= year <= 2100:
            raise ValueError(f"implausible capture_date {v!r}")
        return v

    @model_validator(mode="after")
    def _ok_has_pano(self) -> SVIView:
        if self.status == PanoStatus.OK and not self.pano_id:
            raise ValueError("status OK requires a pano_id")
        return self

    @computed_field
    @property
    def capture_month(self) -> date | None:
        if self.capture_date is None:
            return None
        y, m = map(int, self.capture_date.split("-"))
        return date(y, m, 1)

    @computed_field
    @property
    def image_file(self) -> str | None:
        return image_filename(self.pano_id, self.heading) if self.pano_id else None


class SVICoverage(BaseModel):
    """Dataset-level summary of the SVI campaign for one city."""

    n_sites_sampled: int
    n_sites_with_pano: int
    n_panos: int
    n_views: int
    headings: list[int]
    capture_date_min: str
    capture_date_max: str
    capture_date_median: str
    views_by_capture_year: dict[int, int]

    @computed_field
    @property
    def site_hit_rate(self) -> float:
        return self.n_sites_with_pano / self.n_sites_sampled if self.n_sites_sampled else 0.0
