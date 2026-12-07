"""Shared figure style (the same colours as the site)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NDVI_COLOR = "#008000"
GVI_COLOR = "#8B4513"
CLUSTER_COLORS = {"HH": "green", "HL": "orange", "LH": "blue", "LL": "red", "N/S": "lightgrey"}
DPI = 300

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 12,
    }
)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
