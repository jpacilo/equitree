"""RQ1 figures: concentration curves (+ within-quintile boxplots) and CI spread."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from equitree.analysis.concentration import (
    QUINTILE_EDGES,
    concentration_curve,
    interpolate_curve,
    population_quintile_values,
)
from equitree.schemas.analysis import ConcentrationResult
from equitree.viz.style import GVI_COLOR, NDVI_COLOR, plt

CENTERS = [0.1, 0.3, 0.5, 0.7, 0.9]


def _curve(ax, curve: pd.DataFrame, title: str, legend: bool):
    x = np.array(QUINTILE_EDGES)
    ax.plot([0, 1], [0, 1], ls="--", lw=2, color="grey", label="Equality", zorder=1)
    for m, c, lab in (("ndvi", NDVI_COLOR, "NDVI"), ("gvi", GVI_COLOR, "GVI")):
        y = interpolate_curve(curve, m)
        ax.plot(x, y, lw=2, color=c, label=lab, zorder=3)
        ax.scatter(x, y, s=50, color=c, zorder=5)
    ax.set(
        title=title,
        xlabel="Cum. population (poor → rich)",
        ylabel="Cum. greenery exposure",
        yticks=[0, 0.25, 0.5, 0.75, 1.0],
    )
    ax.grid(True, lw=0.5)
    if legend:
        ax.legend(loc="upper left", frameon=False)


def _boxes(ax, curve: pd.DataFrame):
    for m, c, off in (("ndvi", NDVI_COLOR, -0.03), ("gvi", GVI_COLOR, 0.03)):
        for pos, vals in zip(CENTERS, population_quintile_values(curve, m), strict=True):
            if len(vals) == 0:
                continue
            ax.boxplot(
                [vals],
                positions=[pos + off],
                widths=0.05,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=c, edgecolor=c),
                medianprops=dict(color="black", lw=4),
                whiskerprops=dict(color=c, lw=1.5),
                capprops=dict(color=c, lw=1.5),
            )
    ax.set_xlim(0, 1)
    ax.set_xticks(CENTERS, ["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax.set(xlabel="Wealth quintile (population)", ylabel="Green index")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(True, axis="y", lw=0.5)


def curve_with_boxplots(cells: pd.DataFrame, res: ConcentrationResult, label: str | None = None):
    curve = concentration_curve(cells)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [1, 2]})
    fig.text(
        0.0, 0.5, label or res.name, rotation=90, va="center", ha="center", fontsize=13, fontweight="bold"
    )
    _curve(a1, curve, f"CI NDVI {res.ci_ndvi:+.3f} | GVI {res.ci_gvi:+.3f}", legend=False)
    _boxes(a2, curve)
    a2.set_title(f"median NDVI {res.median_ndvi:.3f} | GVI {res.median_gvi:.3f}")
    fig.tight_layout()
    return fig


def city_curve(cells: pd.DataFrame, res: ConcentrationResult):
    fig, ax = plt.subplots(figsize=(5, 5))
    _curve(
        ax,
        concentration_curve(cells),
        f"{res.name}\nCI NDVI {res.ci_ndvi:+.3f} | GVI {res.ci_gvi:+.3f}",
        True,
    )
    return fig


def ci_distribution(barangays: list[ConcentrationResult], city: ConcentrationResult):
    """Barangay CI spread (violin + strip), city CI as reference lines."""
    df = pd.DataFrame([{"NDVI": b.ci_ndvi, "GVI": b.ci_gvi} for b in barangays])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    parts = ax.violinplot([df.NDVI, df.GVI], positions=[1, 2], showmedians=True, widths=0.7)
    for body, c in zip(parts["bodies"], (NDVI_COLOR, GVI_COLOR), strict=True):
        body.set_facecolor(c)
        body.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, (col, c) in enumerate((("NDVI", NDVI_COLOR), ("GVI", GVI_COLOR)), start=1):
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(df)), df[col], s=12, color=c, alpha=0.8)
        ax.hlines(getattr(city, f"ci_{col.lower()}"), i - 0.35, i + 0.35, color=c, ls="--", lw=1.5)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks([1, 2], ["NDVI", "GVI"])
    ax.set_ylabel("Concentration index (CI)")
    ax.set_title(f"{len(df)} barangays · dashed = city CI\n< 0 pro-poor · > 0 pro-rich")
    return fig
