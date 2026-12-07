"""RQ2 figures: LISA cluster maps, bivariate Moran scatter, cluster shares."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import lag_spatial
from matplotlib.patches import Patch

from equitree.geo.h3grid import cells_to_gdf
from equitree.schemas.analysis import CLUSTER_LABELS, CLUSTER_ORDER, LISAResult
from equitree.viz.style import CLUSTER_COLORS, plt


def cluster_map(
    lisa_cells: pd.DataFrame,
    col: str,
    title: str,
    grid: gpd.GeoDataFrame,
    bounds: gpd.GeoDataFrame,
    legend_suffix: str = "sig.",
):
    gdf = cells_to_gdf(lisa_cells.h3_uid).assign(cluster=lisa_cells[col].to_numpy())
    fig, ax = plt.subplots(figsize=(8, 8))
    bounds.plot(ax=ax, color="white", edgecolor="black", lw=1.0, zorder=0)
    grid.plot(ax=ax, facecolor="none", edgecolor="lightgrey", lw=0.8, zorder=1)
    gdf.plot(ax=ax, color=gdf.cluster.map(CLUSTER_COLORS), edgecolor="black", lw=0.15, zorder=2)
    present = set(gdf.cluster)
    handles = [
        Patch(
            facecolor=CLUSTER_COLORS[c],
            edgecolor="black",
            label=f"{c} ({legend_suffix})" if c != "N/S" else "N/S",
        )
        for c in CLUSTER_ORDER
        if c in present
    ]
    ax.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_axis_off()
    ax.set_title(title)
    return fig


def agreement_map(lisa_cells: pd.DataFrame, grid: gpd.GeoDataFrame, bounds: gpd.GeoDataFrame):
    agree = lisa_cells.loc[
        (lisa_cells.cluster_ndvi == lisa_cells.cluster_gvi) & (lisa_cells.cluster_ndvi != "N/S")
    ]
    d = agree.assign(cluster_agree=agree.cluster_ndvi)
    return cluster_map(d, "cluster_agree", "LISA agreement: NDVI & GVI (significant)", grid, bounds, "agree")


def moran_scatter(cells: pd.DataFrame, w, metric: str, res: LISAResult, x_col: str = "wealth_index"):
    x = cells[x_col].to_numpy(float)
    y = cells[f"{metric}_mean_z"].to_numpy(float)
    xs, ys = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    lag = lag_spatial(w, ys)
    colors = cells[f"cluster_{metric}"].map(CLUSTER_COLORS)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(xs, lag, s=40, alpha=0.7, c=colors, edgecolor="white", lw=0.3)
    ax.axhline(0, color="black", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(0, color="black", ls="--", lw=1.2, alpha=0.7)
    b, a = np.polyfit(xs, lag, 1)
    xx = np.linspace(xs.min(), xs.max(), 50)
    ax.plot(xx, a + b * xx, color="black", lw=1)
    name = metric.upper()
    ax.set(
        xlabel="Wealth index (standardised)",
        ylabel=f"Neighbours' {name} (spatial lag, standardised)",
        title=f"Bivariate Moran: wealth vs {name}",
    )
    for (qx, qy), lab in {
        (0.97, 0.97): "HH",
        (0.03, 0.97): "LH",
        (0.03, 0.03): "LL",
        (0.97, 0.03): "HL",
    }.items():
        ax.text(
            qx,
            qy,
            f"{lab}\n{CLUSTER_LABELS[lab]}",
            transform=ax.transAxes,
            ha="right" if qx > 0.5 else "left",
            va="top" if qy > 0.5 else "bottom",
            fontsize=10,
            color=CLUSTER_COLORS[lab],
            fontweight="bold",
        )
    ax.text(
        0.5,
        0.02,
        f"mean local I = {res.mean_local_i:.2f}  ·  Moran BV I = {res.moran_bv_i:.2f} "
        f"(p = {res.moran_bv_p_sim:.3f})",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    handles = [Patch(facecolor=CLUSTER_COLORS[c], label=c) for c in CLUSTER_ORDER]
    ax.legend(handles=handles, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    return fig


def cluster_shares(ndvi: LISAResult, gvi: LISAResult):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, res in zip(axes, (ndvi, gvi), strict=True):
        labs = [c.cluster for c in res.clusters]
        vals = [c.pop_share for c in res.clusters]
        ax.bar(labs, vals, color=[CLUSTER_COLORS[c] for c in labs], edgecolor="black", lw=0.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1%}", ha="center", va="bottom")
        ax.set_title(f"{res.metric.upper()}: population share by cluster")
    axes[0].set_ylabel("Share of population")
    fig.tight_layout()
    return fig
