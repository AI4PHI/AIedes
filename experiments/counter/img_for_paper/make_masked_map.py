"""Counter map restricted to where it is supported (revised Fig. 7).

Same June-September monthly means as make_autoregressive_map.py, with:

- a binned logarithmic colour scale, so that the few coastal cells with very
  high rates no longer set the scale for the whole continent;
- the rate hidden where the map is not supported:
  * outside the area of applicability (area_of_applicability.py) in at least
    half of the month's assessed dates: muted blue-grey;
  * where the paper's Classifier predicts absence: mean probability of its
    five saved models < 0.5 on the CORDEX 2011-2020 climatology, for every grid
    cell (experiments/classifier/europe_classifier_map.py), not only the cells
    with an ECDC label: light grey.
- only Europe is mapped: Natural Earth countries whose continent is Europe,
  plus Cyprus (an EU member with training traps). Other land is left white.

It only reads saved results; it never trains or projects.

    python experiments/counter/img_for_paper/make_masked_map.py [--input MONTHLY.nc] [--name NAME]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from AIedes.projection.counter_projection import local_land_mask, sea_of_azov_mask

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiments/counter/results"
DEFAULT_INPUT = RESULTS / "europe_projection_autoregressive_64_32/predictions_2020_autoregressive_all_folds_monthly.nc"
AOA = RESULTS / "area_of_applicability/aoa_2020_monthly.nc"
CLASSIFIER = ROOT / "experiments/classifier/paper_results/europe_projection/classifier_presence_2011_2020.nc"
EUROPE_EXTRA = ("CYP",)  # Natural Earth puts Cyprus in Asia
DESTINATION = ROOT / "paper/img"
MONTHS = (6, 7, 8, 9)
BINS = [0, 1, 2, 5, 10, 20, 50, 100]  # eggs per week; values above 100 have their own colour
# Softened YlOrRd: the 0.15-0.85 part of the scale, chroma x0.7 in OKLab, 8 colours evenly
# spaced in lightness (OKLab L 93 to 52): cream to brick red, no very dark red.
RAMP = ["#f8eab3", "#f2d291", "#edb778", "#e89c69", "#e37e5b", "#d9614e", "#c64c42", "#ad3e3d"]
ABSENT = "#e1e3e7"  # very light cool grey: land without the species, kept in the background
OUTSIDE = "#b9c6d3"  # muted blue-grey: outside the area of applicability


def classifier_presence(latitude, longitude, max_distance=0.15):
    """1 where the nearest CORDEX cell is predicted present, 0 absent, NaN if no cell is near."""
    with xr.open_dataset(CLASSIFIER) as source:
        cells = np.c_[source.lat.values.ravel(), source.lon.values.ravel()]
        probability = source.presence_probability.values.ravel()
    keep = np.isfinite(probability)
    grid_lat, grid_lon = np.meshgrid(latitude, longitude, indexing="ij")
    distance, nearest = cKDTree(cells[keep]).query(np.c_[grid_lat.ravel(), grid_lon.ravel()])
    presence = (probability[keep][nearest] >= 0.5).astype(float)
    presence[distance > max_distance] = np.nan
    return presence.reshape(grid_lat.shape)


def europe(latitude, longitude):
    """True where the cell centre lies in a European country (Natural Earth 1:50m)."""
    import cartopy.io.shapereader as shapereader
    import geopandas
    import shapely
    countries = geopandas.read_file(shapereader.natural_earth("50m", "cultural", "admin_0_countries"))
    region = countries[(countries.CONTINENT == "Europe") | countries.ADM0_A3.isin(EUROPE_EXTRA)].union_all()
    grid_lat, grid_lon = np.meshgrid(latitude, longitude, indexing="ij")
    # Coastal cells whose centre falls just offshore count as Europe if a neighbour does.
    inside = shapely.contains_xy(region.buffer(0.1), grid_lon, grid_lat)
    return inside


def monthly_layers(input_path):
    """Monthly rate, and the two masks, on the projection grid."""
    with xr.open_dataset(input_path) as source:
        rate = source.weekly_rate.load()
    if rate.sizes["time"] > 12:  # daily projection: monthly means, as in the monthly file
        rate = rate.resample(time="1ME").mean()
    rate = rate.where(rate.time.dt.month.isin(MONTHS), drop=True)
    # Land as in the unmasked map (make_autoregressive_map.py), without its two rectangles over Lakes Ladoga and Onega:
    # those cells are now covered by the Classifier mask.
    rate = rate.where(local_land_mask(rate) & ~sea_of_azov_mask(rate))
    with xr.open_dataset(AOA) as source:
        inside = source.inside_share.load()
    inside = inside.where(inside.time.dt.month.isin(MONTHS), drop=True)
    if not (np.allclose(inside.latitude, rate.latitude) and np.allclose(inside.longitude, rate.longitude)):
        raise ValueError("Area of applicability and projection grids differ")
    presence = classifier_presence(rate.latitude.to_numpy(), rate.longitude.to_numpy())
    rate = rate.where(europe(rate.latitude.to_numpy(), rate.longitude.to_numpy()))
    return rate, inside.to_numpy() >= 0.5, presence


def summary(rate, inside, presence):
    land = np.isfinite(rate.to_numpy())
    shown = land & inside & (presence[None] == 1)
    return pd.DataFrame({
        "month": rate.time.dt.month.to_numpy(),
        "european_land_cells": land.sum((1, 2)),
        "outside_aoa": (land & ~inside).sum((1, 2)),
        "classifier_absent": (land & inside & (presence[None] != 1)).sum((1, 2)),
        "shown": shown.sum((1, 2)),
        "share_of_eggs_shown": [np.nansum(r[s]) / np.nansum(r[l]) for r, s, l in zip(rate.to_numpy(), shown, land)],
    })


def plot(rate, inside, presence, path_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from make_autoregressive_map import coordinate_edges

    # One colour per bin, plus one for values above the last edge.
    cmap = colors.ListedColormap(RAMP)
    norm = colors.BoundaryNorm(BINS, cmap.N, extend="max")
    lon_edges = coordinate_edges(rate.longitude.to_numpy())
    lat_edges = coordinate_edges(rate.latitude.to_numpy())
    extent = [lon_edges.min(), lon_edges.max(), lat_edges.min(), lat_edges.max()]

    figure = plt.figure(figsize=(10, 10))
    axes = [figure.add_subplot(2, 2, i + 1, projection=ccrs.Mercator()) for i in range(len(MONTHS))]
    figure.subplots_adjust(left=.05, right=.95, top=.95, bottom=.08, wspace=.05, hspace=.07)
    for axis, timestamp, values, ok in zip(axes, rate.time.to_numpy(), rate.to_numpy(), inside):
        land = np.isfinite(values)
        background = np.where(land & ~ok, 1.0, np.where(land & (presence != 1), 0.0, np.nan))
        shown = np.where(land & ok & (presence == 1), values, np.nan)
        axis.set_extent(extent, crs=ccrs.PlateCarree())
        kwargs = dict(shading="auto", transform=ccrs.PlateCarree(), rasterized=True)
        axis.pcolormesh(lon_edges, lat_edges, background, cmap=colors.ListedColormap([ABSENT, OUTSIDE]),
                        vmin=0, vmax=1, zorder=1, **kwargs)
        mesh = axis.pcolormesh(lon_edges, lat_edges, shown, cmap=cmap, norm=norm, zorder=2, **kwargs)
        axis.coastlines("50m", linewidth=.4, color="#8c8c8c", zorder=3)
        axis.add_feature(cfeature.BORDERS, linewidth=.3, edgecolor="#8c8c8c", zorder=3)
        axis.set_title(pd.Timestamp(timestamp).strftime("%B"), fontsize=12)
        for spine in axis.spines.values():
            spine.set_edgecolor("lightgray")
            spine.set_linewidth(.3)
    bar = figure.colorbar(mesh, ax=axes, orientation="vertical", fraction=.026, pad=.04, spacing="uniform")
    bar.set_ticks(BINS)
    bar.set_label("Weekly egg-laying rate (eggs per trap per week)")
    figure.legend(handles=[Patch(facecolor=ABSENT, label="Classifier: absence"),
                           Patch(facecolor=OUTSIDE, label="Outside the area of applicability")],
                  loc="lower center", ncol=2, frameon=False, fontsize=10)
    figure.savefig(f"{path_stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(f"{path_stem}.pdf", bbox_inches="tight", dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--name", default="weekly_rates_map_masked")
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    rate, inside, presence = monthly_layers(args.input)
    table = summary(rate, inside, presence)
    table.to_csv(RESULTS / "area_of_applicability" / f"{args.name}_summary.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))
    plot(rate, inside, presence, args.destination / args.name)


if __name__ == "__main__":
    main()
