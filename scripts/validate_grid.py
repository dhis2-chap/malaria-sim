"""Compare a gridded simulation with reported cases by region, month by month.

    uv run --extra grid --group dev python scripts/validate_grid.py SIM.nc --cases cases.csv \\
        --regions regions.geojson --fitted 2022 2024 --out validation

Sums the simulated treated cases (``incidence``) of the cells in each region by month and sets them beside the
reported cases. Prints, per region: cases per 1,000 a year in the fitted years and in each later year, the
correlation of the monthly series (log(cases + 1)), and the correlation of the yearly totals over all years (do
the years the simulation calls bad match those the data does?). Writes ``monthly.csv`` and ``regions.png``,
monthly cases per 1,000 per region with the fitted years shaded.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_grid import region_of_cells

OBSERVED, SIMULATED = "#1f1f1f", "#257de0"
MUTED, GRID, SHADE = "#6b6b6b", "#e6e6e6", "#f3f3f3"


def monthly(sim: xr.Dataset, regions: Path) -> pd.DataFrame:
    region, names = region_of_cells(sim, regions)
    one_hot = (region.reshape(-1, 1) == np.arange(len(names))[None, :]).astype(float)
    daily = np.nan_to_num(sim["incidence"].values).reshape(sim.sizes["time"], -1) @ one_hot
    population = np.nan_to_num(sim["population"].values).reshape(-1) @ one_hot
    months = pd.DatetimeIndex(sim["time"].values).strftime("%Y-%m")
    frame = pd.DataFrame(daily, columns=names).groupby(months).sum()
    days = pd.Series(1, index=months).groupby(level=0).size()
    frame = frame[days.reindex(frame.index).values >= 28]  # complete months only
    out = frame.stack().rename("simulated").reset_index()
    out.columns = ["time_period", "location", "simulated"]
    return out.assign(sim_population=out["location"].map(dict(zip(names, population))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("simulation", type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--regions", required=True, type=Path)
    parser.add_argument("--fitted", type=int, nargs=2, metavar=("FIRST", "LAST"), help="years used in calibration")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    sim = monthly(xr.open_dataset(args.simulation), args.regions)
    cases = pd.read_csv(args.cases)[["time_period", "location", "disease_cases", "population"]]
    both = sim.merge(cases, on=["time_period", "location"])
    both["observed_per_1000"] = both["disease_cases"] / both["population"] * 1000
    both["simulated_per_1000"] = both["simulated"] / both["sim_population"] * 1000
    both["year"] = both["time_period"].str[:4].astype(int)
    both.to_csv(args.out / "monthly.csv", index=False)

    rows = []
    for name, group in both.groupby("location"):
        yearly = group.groupby("year")[["observed_per_1000", "simulated_per_1000"]].sum()
        full = group.groupby("year").size() == 12
        yearly = yearly[full]
        row = {"region": name}
        if args.fitted:
            fitted = yearly.loc[args.fitted[0]: args.fitted[1]].mean()
            row.update({"fit_obs": fitted["observed_per_1000"], "fit_sim": fitted["simulated_per_1000"]})
        for year in yearly.index:
            if not args.fitted or year > args.fitted[1]:
                row.update({f"{year}_obs": yearly.loc[year, "observed_per_1000"],
                            f"{year}_sim": yearly.loc[year, "simulated_per_1000"]})
        row["r_monthly"] = np.corrcoef(np.log1p(group["observed_per_1000"]), np.log1p(group["simulated_per_1000"]))[0, 1]
        row["r_yearly"] = (np.corrcoef(yearly["observed_per_1000"], yearly["simulated_per_1000"])[0, 1]
                           if len(yearly) > 2 else np.nan)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("region")
    pd.set_option("display.width", 200)
    print(table.round(2).to_string())
    print(f"median r_monthly {table['r_monthly'].median():.2f}, median r_yearly {table['r_yearly'].median():.2f}")
    table.to_csv(args.out / "regions.csv")

    names = sorted(both["location"].unique())
    columns = 4
    fig, axes = plt.subplots(int(np.ceil(len(names) / columns)), columns, figsize=(14, 2.4 * np.ceil(len(names) / columns)),
                             layout="constrained", sharex=True)
    for ax, name in zip(axes.ravel(), names):
        group = both[both["location"] == name]
        time = pd.to_datetime(group["time_period"])
        if args.fitted:
            ax.axvspan(pd.Timestamp(f"{args.fitted[0]}-01-01"), pd.Timestamp(f"{args.fitted[1]}-12-31"), color=SHADE, lw=0)
        ax.plot(time, group["observed_per_1000"], color=OBSERVED, lw=1.6, label="reported")
        ax.plot(time, group["simulated_per_1000"], color=SIMULATED, lw=2, label="simulated")
        ax.set_title(name, loc="left", fontsize=9)
        ax.set_ylim(0, None)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    axes.ravel()[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Cases per 1,000 a month by region" + (f" (shaded: fitted, {args.fitted[0]}-{args.fitted[1]})"
                                                       if args.fitted else ""), x=0.01, ha="left", fontsize=10)
    fig.savefig(args.out / "regions.png", dpi=120, facecolor="white")


if __name__ == "__main__":
    main()
