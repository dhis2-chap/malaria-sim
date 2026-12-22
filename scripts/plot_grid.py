"""Plot a gridded simulation from ``simulate_grid.py``: a map of mean prevalence, and population-weighted
daily prevalence and clinical incidence over time.

    uv run --extra grid python scripts/plot_grid.py OUT.nc OUT.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

from malaria_sim import grid

# Sequential blue, light to dark (one hue for magnitude).
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
LINE = "#257de0"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(path, out):
    sim = xr.open_dataset(path)
    fig = plt.figure(figsize=(12, 5.2), layout="constrained")
    spec = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])

    ax = fig.add_subplot(spec[:, 0])
    mean = sim["prevalence"].mean("time")
    image = ax.pcolormesh(sim["x"], sim["y"], mean, cmap=BLUES, vmin=0, vmax=float(mean.max()), shading="nearest")
    ax.set_aspect(1 / np.cos(np.deg2rad(float(sim["y"].mean()))))  # km-true at the mean latitude
    ax.set_title("Mean prevalence (share infected), all days", loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.7, pad=0.02)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_visible(False)

    prevalence = grid.population_weighted(sim, "prevalence")
    ax = fig.add_subplot(spec[0, 1])
    ax.plot(prevalence["time"], prevalence, color=LINE, linewidth=2)
    ax.set_title("Prevalence, population-weighted, daily", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, None)
    style(ax)

    per_1000 = sim["incidence"].sum(("y", "x")) / sim["population"].sum() * 1000
    resampled = per_1000.resample(time="7D")
    weekly = resampled.sum().where(resampled.count() == 7, drop=True)  # complete weeks only
    ax = fig.add_subplot(spec[1, 1], sharex=ax)
    ax.plot(weekly["time"], weekly, color=LINE, linewidth=2)
    ax.set_title("Treated clinical cases per 1,000 people, weekly", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, None)
    style(ax)

    fig.savefig(out, dpi=130, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:3])
