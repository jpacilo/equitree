"""Choropleths of the analysis layers."""

from __future__ import annotations

import geopandas as gpd

from equitree.viz.style import plt

LAYERS = {
    "wealth_index": ("Wealth index (PC1)", "RdYlBu_r"),
    "ndvi_mean": ("NDVI (Sentinel-2, 2024)", "Greens"),
    "gvi_mean": ("GVI (street view)", "YlGn"),
    "pop_sum": ("Population (WorldPop)", "Purples"),
    "ntl_log": ("Night lights, log1p (VIIRS 2024)", "magma"),
    "building_density": ("Building density (%)", "Oranges"),
}


def layer_panel(cells: gpd.GeoDataFrame, bounds: gpd.GeoDataFrame, cols=tuple(LAYERS)):
    n = len(cols)
    ncols = 3
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5.2 * nrows))
    for ax, col in zip(axes.ravel(), cols, strict=False):
        title, cmap = LAYERS[col]
        bounds.plot(ax=ax, color="whitesmoke", edgecolor="black", lw=0.8)
        cells.plot(ax=ax, column=col, cmap=cmap, legend=True, lw=0, legend_kwds={"shrink": 0.6})
        ax.set_title(title)
        ax.set_axis_off()
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def wealth_inputs(cells: gpd.GeoDataFrame, bounds: gpd.GeoDataFrame):
    """NTL, building density and the resulting wealth index side by side."""
    return layer_panel(cells, bounds, ("ntl_log", "building_density", "wealth_index"))
