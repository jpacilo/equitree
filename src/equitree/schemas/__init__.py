"""Pydantic data contracts. Import-light on purpose (pydantic only), so
``results.json`` can be validated without the geo/ML stack."""

from equitree.schemas.analysis import (
    CLUSTER_LABELS,
    CLUSTER_ORDER,
    BarangaySummary,
    ConcentrationResult,
    ExposureShares,
    LISAClusterSummary,
    LISAResult,
    QuintileGreenery,
    RQ1Results,
    RQ2Results,
    StudyResults,
    WealthIndexSummary,
)
from equitree.schemas.segmentation import (
    LabelDatasetSummary,
    LabelRecord,
    LabelSplitSummary,
    ModelCard,
    PanoGVI,
    SegmentationMetrics,
    ViewPrediction,
)
from equitree.schemas.svi import (
    PanoStatus,
    SVICoverage,
    SVIRequest,
    SVISite,
    SVIView,
    image_filename,
    parse_image_filename,
)

__all__ = [
    "CLUSTER_LABELS",
    "CLUSTER_ORDER",
    "BarangaySummary",
    "ConcentrationResult",
    "ExposureShares",
    "LISAClusterSummary",
    "LISAResult",
    "LabelDatasetSummary",
    "LabelRecord",
    "LabelSplitSummary",
    "ModelCard",
    "PanoGVI",
    "PanoStatus",
    "QuintileGreenery",
    "RQ1Results",
    "RQ2Results",
    "SVICoverage",
    "SVIRequest",
    "SVISite",
    "SVIView",
    "SegmentationMetrics",
    "StudyResults",
    "ViewPrediction",
    "WealthIndexSummary",
    "image_filename",
    "parse_image_filename",
]
