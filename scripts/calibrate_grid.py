"""Calibrate the daily grid simulator to reported cases by region.

Data: a Chap dataset of monthly cases by region (``time_period``, ``location``, ``disease_cases``,
``population``) with a GeoJSON of the regions (feature id = location). Simulated treated cases are compared with
reported cases as they are (all treated cases reported).

Two kinds of parameters are fitted together:

- a **habitat multiplier per region** (larval habitat relative to what climate and urbanisation give), which sets
  each region's level: treated cases per 1,000 people a year. It stands for whatever the covariates miss
  (interventions, land cover, mining, access to care), so it holds only for the period and places fitted;
- **global parameters** (by default the rainfall-to-habitat settings, imported infections, long-distance travel
  and immunity), which set what the multipliers cannot: each region's seasonal pattern (its share of cases in
  each calendar month), the floor where there is no local transmission, and how many clinical cases high
  transmission can give.

For each point of the global parameters, the multipliers are refitted by a few secant steps on log(rate + 1),
starting from the last ones. The loss (``Problem.loss``) is the mean squared error of log(rate + 1) over regions (left
where a multiplier is at its bound), plus ``--season-weight`` times that of the monthly shares, plus
``--year-weight`` times that of each region's yearly rates about their mean (the climate's year-to-year effect).
The search is a Latin hypercube, then Nelder-Mead from the best point, on the coarser temperature grid by
default. Everything is deterministic: one seed (common random numbers) and no spread between cells beyond
climate and urbanisation (``NO_SPREAD``). The multipliers are then refitted on ``--final-grid`` (the grid that
will be simulated).

    uv run --extra grid --group dev python scripts/calibrate_grid.py output/grid_calibration \\
        --rainfall chirps.icechunk --temperature era5land.icechunk --population pop.nc \\
        --cases chap_SEN_admin1_monthly.csv --regions chap_SEN_admin1_monthly.geojson --years 2022 2024

Writes ``evaluations.csv`` (every global point tried), ``priors.yaml`` (the fixed and fitted values, over the grid
defaults), ``habitat_multiplier.nc`` (the multipliers as a raster on the final grid, for ``simulate_grid.py
--habitat-multiplier``) and ``fit.csv`` (observed and simulated rate per region and share per region and month).
``--from-priors`` skips the search and only fits the multipliers for the values in that file.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from matplotlib.path import Path as Polygon

from malaria_sim import config, grid, rasters
from malaria_sim.calibration import TRANSFORMS, as_overrides, from_unit, with_values

RANGES = {
    "habitat_half_saturation_mm": {"low": 10.0, "high": 2000.0, "scale": "log"},
    "water_memory_days": {"low": 3.0, "high": 90.0, "scale": "log"},
    "permanent_habitat": {"low": 0.0005, "high": 0.3, "scale": "log"},
    "imported_per_1000_per_year": {"low": 0.05, "high": 20.0, "scale": "log"},
    "national_travel": {"low": 0.0005, "high": 0.2, "scale": "log"},
    "immunity_years": {"low": 0.3, "high": 6.0, "scale": "log"},
    "clinical_probability_immune": {"low": 0.03, "high": 0.7, "scale": "log"},
}
# Fixed during the fit. Urban factors cannot be told apart from the region multipliers with regional data, so
# they are set from the literature: urban EIR in Africa is about a tenth of rural (Hay et al. 2005, Nat Rev
# Microbiol 3:81-90; Kabaria et al. 2016, Malar J 16:49 for urban PfPR).
FIXED = {"urban_habitat_factor": 0.1, "periurban_habitat_factor": 0.3}
NO_SPREAD = ("larval_capacity", "treatment_seeking", "imported_per_1000_per_year")
OFFSET_BOUNDS = (-7.0, 6.0)


def to_unit(values: dict, ranges: dict) -> np.ndarray:
    out = []
    for name, spec in ranges.items():
        forward, _ = TRANSFORMS[spec.get("scale", "linear")]
        low, high = forward(spec["low"]), forward(spec["high"])
        out.append((forward(values[name]) - low) / (high - low))
    return np.clip(np.array(out), 0, 1)


def region_of_cells(covariates, geojson: Path):
    """Index of the region holding each grid cell's centre (-1 for none), (y, x), and the region names."""
    features = json.loads(geojson.read_text())["features"]
    yy, xx = np.meshgrid(covariates["y"].values, covariates["x"].values, indexing="ij")
    points = np.c_[xx.ravel(), yy.ravel()]
    region = np.full(len(points), -1)
    for i, feature in enumerate(features):
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            region[Polygon(np.asarray(polygon[0])).contains_points(points) & (region < 0)] = i
    return region.reshape(yy.shape), [f["properties"]["id"] for f in features]


def observed(cases: pd.DataFrame, names: list[str], years: tuple[int, int]) -> dict[str, np.ndarray]:
    """Per region: cases per 1,000 a year (``rate``, R), in each year (``yearly``, R by years), and the share of
    its cases in each calendar month (``share``, R by 12)."""
    df = cases.assign(year=cases["time_period"].str[:4].astype(int), month=cases["time_period"].str[5:7].astype(int))
    df = df[(df["year"] >= years[0]) & (df["year"] <= years[1])]
    df = df.assign(per_1000=df["disease_cases"] / df["population"] * 1000)
    yearly = df.pivot_table(index="location", columns="year", values="per_1000", aggfunc="sum")
    yearly = yearly.reindex(index=names, columns=range(years[0], years[1] + 1)).to_numpy(float)
    by_month = df.pivot_table(index="location", columns="month", values="disease_cases", aggfunc="sum")
    by_month = by_month.reindex(index=names, columns=range(1, 13)).to_numpy(float)
    return {"rate": yearly.mean(axis=1), "yearly": yearly, "share": by_month / by_month.sum(axis=1, keepdims=True)}


def simulated(sim, region: np.ndarray, n_regions: int) -> dict[str, np.ndarray]:
    """As ``observed``, from a simulation."""
    one_hot = (region.reshape(-1, 1) == np.arange(n_regions)[None, :]).astype(float)
    incidence = np.nan_to_num(sim["incidence"].values).reshape(sim.sizes["time"], -1) @ one_hot  # (time, R)
    population = np.nan_to_num(sim["population"].values).reshape(-1) @ one_hot
    time = pd.DatetimeIndex(sim["time"].values)
    years = sorted(set(time.year))
    yearly = np.stack([incidence[time.year == y].sum(axis=0) for y in years], axis=1) / np.maximum(population, 1)[:, None] * 1000
    by_month = np.stack([incidence[time.month == m].sum(axis=0) for m in range(1, 13)], axis=1)  # (R, 12)
    return {"rate": yearly.mean(axis=1), "yearly": yearly,
            "share": by_month / np.maximum(by_month.sum(axis=1, keepdims=True), 1e-12)}


class Problem:
    """The data, the simulator and the region multipliers of one calibration."""

    def __init__(self, covariates, regions: Path, cases: pd.DataFrame, years, base: dict, seed: int,
                 weights: dict[str, float], smc_regions: list[str] = ()):
        self.region, self.names = region_of_cells(covariates, regions)
        unknown = sorted(set(smc_regions) - set(self.names))
        if unknown:
            raise ValueError(f"unknown SMC regions {unknown}; regions are {self.names}")
        smc = np.isin(self.region, [self.names.index(name) for name in smc_regions]).astype(np.float32)
        self.covariates = covariates.assign(smc_coverage=(("y", "x"), smc))
        self.obs = observed(cases, self.names, tuple(years))
        self.base, self.seed, self.weights = base, seed, weights
        self.offsets = np.zeros(len(self.names))

    def simulate(self, values: dict, offsets: np.ndarray):
        multiplier = np.where(self.region >= 0, np.exp(offsets[np.maximum(self.region, 0)]), 1.0)
        covariates = self.covariates.assign(habitat_multiplier=(("y", "x"), multiplier))
        sim, _ = grid.run(covariates, with_values(self.base, values), self.seed)
        return simulated(sim, self.region, len(self.names))

    def fit_offsets(self, values: dict, steps: int, verbose: bool = False, tolerance: float = 0.03):
        """Secant steps on each region's log offset, from the current offsets, until the rms log error is below
        ``tolerance`` (or the regions left cannot get closer within their bounds) or after ``steps``; returns the
        summaries (``simulated``) at each region's best step. Converging every time keeps the loss a function of
        the global values only, not of the path."""
        target = np.log(self.obs["rate"] + 1)
        offsets, previous = self.offsets.copy(), None
        best = None  # per region: the offset with the smallest error so far, its error, and its summaries
        for step in range(steps + 1):
            summary = self.simulate(values, offsets)
            current = np.log(summary["rate"] + 1)
            signed = target - current
            if best is None:
                best = {"offsets": offsets.copy(), "error": signed, **summary}
            else:  # regions interact only weakly (through travel), so each keeps its own best step
                better = np.abs(signed) < np.abs(best["error"])
                new = {"offsets": offsets, "error": signed, **summary}
                best = {key: np.where(better.reshape(-1, *[1] * (np.ndim(value) - 1)), new[key], value)
                        for key, value in best.items()}
            error = np.abs(best["error"])
            if verbose:
                print(f"  multipliers step {step}: rms log error {np.sqrt(np.mean(error ** 2)):.3f}", flush=True)
            # A region at a bound that would need to go past it can get no closer.
            stuck = (((best["offsets"] <= OFFSET_BOUNDS[0] + 1e-9) & (best["error"] < 0))
                     | ((best["offsets"] >= OFFSET_BOUNDS[1] - 1e-9) & (best["error"] > 0)))
            if step == steps or np.sqrt(np.mean(np.where(stuck, 0.0, error) ** 2)) < tolerance:
                break
            slope = np.full(len(offsets), 1.5)
            if previous is not None:
                moved = offsets - previous[0]
                ok = np.abs(moved) > 1e-6
                slope = np.where(ok, (current - previous[1]) / np.where(ok, moved, 1.0), 1.5)
            previous = (offsets.copy(), current)
            # Damped: near the threshold of transmission, cases jump with habitat and full steps overshoot.
            offsets = np.clip(offsets + 0.8 * np.clip((target - current) / np.clip(slope, 0.2, 10.0), -2.0, 2.0),
                              *OFFSET_BOUNDS)
        self.offsets = best["offsets"]
        return {key: best[key] for key in ("rate", "yearly", "share")}

    def loss(self, summary) -> tuple[float, dict[str, float]]:
        """Weighted sum of: ``rate``, mean squared error of log(rate + 1) over regions; ``season``, of log(share +
        0.01) over regions and months; ``year``, of each region's log(yearly rate + 1) about its mean over the
        years (does the simulation have the same good and bad years?)."""
        def centred(yearly):
            logged = np.log(yearly + 1)
            return logged - logged.mean(axis=1, keepdims=True)

        parts = {
            "rate": np.mean((np.log(summary["rate"] + 1) - np.log(self.obs["rate"] + 1)) ** 2),
            "season": np.mean((np.log(summary["share"] + 0.01) - np.log(self.obs["share"] + 0.01)) ** 2),
            "year": np.mean((centred(summary["yearly"]) - centred(self.obs["yearly"])) ** 2),
        }
        return parts["rate"] + sum(self.weights[name] * parts[name] for name in ("season", "year")), parts

    def rasters(self) -> dict[str, xr.Dataset]:
        """The static covariates fitted or assumed, for ``simulate_grid.py --static``."""
        values = np.where(self.region >= 0, np.exp(self.offsets[np.maximum(self.region, 0)]), np.nan)
        coords = {"y": self.covariates["y"], "x": self.covariates["x"]}
        return {"habitat_multiplier": xr.Dataset({"habitat_multiplier": (("y", "x"), values.astype(np.float32))}, coords),
                "smc_coverage": xr.Dataset({"smc_coverage": self.covariates["smc_coverage"]}, coords)}

    def fit_table(self, summary) -> pd.DataFrame:
        """Observed and simulated rate per region (``period`` = ``mean``), per year, and share per month."""
        rows = [{"region": name, "period": "mean", "observed": self.obs["rate"][r], "simulated": summary["rate"][r],
                 "habitat_multiplier": float(np.exp(self.offsets[r]))} for r, name in enumerate(self.names)]
        n_years = self.obs["yearly"].shape[1]
        rows += [{"region": name, "period": f"year {y + 1}", "observed": self.obs["yearly"][r, y],
                  "simulated": summary["yearly"][r, y]} for r, name in enumerate(self.names) for y in range(n_years)]
        rows += [{"region": name, "period": f"month {m + 1}", "observed": self.obs["share"][r, m],
                  "simulated": summary["share"][r, m]} for r, name in enumerate(self.names) for m in range(12)]
        return pd.DataFrame(rows)


def nelder_mead(f, x0, step=0.15, max_evals=200, tol=1e-4):
    """Minimise ``f`` over the unit cube (points are clipped into it)."""
    clip = lambda x: np.clip(x, 0, 1)
    n = len(x0)
    simplex = [clip(np.array(x0, float))] + [clip(x0 + step * np.eye(n)[i] * (1 if x0[i] < 0.5 else -1)) for i in range(n)]
    values = [f(x) for x in simplex]
    evals = len(values)
    while evals < max_evals:
        order = np.argsort(values)
        simplex, values = [simplex[i] for i in order], [values[i] for i in order]
        if values[-1] - values[0] < tol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = clip(centroid + (centroid - simplex[-1]))
        fr = f(reflected)
        evals += 1
        if fr < values[0]:
            expanded = clip(centroid + 2 * (centroid - simplex[-1]))
            fe = f(expanded)
            evals += 1
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = clip(centroid + 0.5 * (simplex[-1] - centroid))
            fc = f(contracted)
            evals += 1
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
                values = [values[0]] + [f(x) for x in simplex[1:]]
                evals += n
    best = int(np.argmin(values))
    return simplex[best], values[best]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rainfall", required=True)
    parser.add_argument("--temperature", required=True)
    parser.add_argument("--population", required=True)
    parser.add_argument("--cases", required=True, type=Path, help="Chap CSV of monthly cases by region")
    parser.add_argument("--regions", required=True, type=Path, help="GeoJSON of the regions (feature id = location)")
    parser.add_argument("--years", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--grid", choices=("rainfall", "temperature"), default="temperature",
                        help="grid to search on (default the coarser temperature grid, for speed)")
    parser.add_argument("--final-grid", choices=("rainfall", "temperature"), default="rainfall",
                        help="grid to refit the multipliers on at the end: the one to simulate (default %(default)s)")
    parser.add_argument("--ranges", type=Path, help="YAML of {parameter: {low, high, scale}}; default RANGES")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="fixed values, over FIXED")
    parser.add_argument("--season-weight", type=float, default=1.0)
    parser.add_argument("--year-weight", type=float, default=1.0)
    parser.add_argument("--n-search", type=int, default=60, help="Latin hypercube points before Nelder-Mead")
    parser.add_argument("--max-evals", type=int, default=300, help="Nelder-Mead evaluations")
    parser.add_argument("--inner-steps", type=int, default=8, help="most multiplier steps per global point")
    parser.add_argument("--final-steps", type=int, default=10, help="multiplier steps at the end")
    parser.add_argument("--smc-regions", nargs="*", default=[],
                        help="regions given seasonal malaria chemoprevention (coverage 1 there, 0 elsewhere); fit "
                             "smc_effect by adding it to the ranges and set smc_start_year, e.g. --set smc_start_year=2000")
    parser.add_argument("--from-priors", type=Path, help="skip the search: take the global values from this file")
    parser.add_argument("--within-region-sd", type=float, default=0.0,
                        help=f"spread between cells written to priors.yaml for {', '.join(NO_SPREAD)}. The "
                             "default, 0, reproduces the fitted levels; more gives varied worlds around them, "
                             "but near the threshold of transmission a region's level can move several fold")
    parser.add_argument("--covariates", type=Path,
                        help="NetCDF of (y, x) covariates (scripts/build_covariates.py) added to the grid, so "
                             "the habitat coefficients can be fitted in place of the region multipliers; pair "
                             "it with --inner-steps 0 --final-steps 0 to hold every multiplier at 1")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    ranges = yaml.safe_load(args.ranges.read_text()) if args.ranges else RANGES
    fixed = {**FIXED, **{k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in args.set)}}
    cases = pd.read_csv(args.cases)

    extra = xr.open_dataset(args.covariates).load() if args.covariates else None

    def load(which):
        covariates = rasters.load(args.rainfall, args.temperature, args.population, grid=which,
                                  start=f"{args.years[0]}-01-01", end=f"{args.years[1]}-12-31").load()
        if extra is not None:  # interpolated to this grid, which may be coarser than the one they were built on
            y, x = covariates["y"].values, covariates["x"].values
            for name, layer in extra.data_vars.items():
                values = rasters.regrid(layer, y, x, "mean")
                covariates[name] = (("y", "x"), np.nan_to_num(values).astype(np.float32))
        return covariates

    base = with_values(grid.default_priors(), {**fixed, **{f"{name}.sd": 0.0 for name in NO_SPREAD}})
    if args.from_priors:
        base = with_values(config.merge_priors(base, yaml.safe_load(args.from_priors.read_text())),
                           {f"{name}.sd": 0.0 for name in NO_SPREAD})
    weights = {"season": args.season_weight, "year": args.year_weight}
    problem = Problem(load(args.grid), args.regions, cases, args.years, base, args.seed, weights, args.smc_regions)
    print(f"{len(problem.names)} regions, {int((problem.region >= 0).sum())} cells in them; cases per 1,000 a year:",
          dict(zip(problem.names, problem.obs["rate"].round(1))), flush=True)

    best = {}
    if not args.from_priors:
        log = []

        def objective(u):
            values = from_unit(u, ranges)
            start = time.time()
            loss, parts = problem.loss(problem.fit_offsets(values, args.inner_steps))
            log.append({**values, "loss": loss, **{f"{k}_error": v for k, v in parts.items()},
                        "seconds": time.time() - start})
            pd.DataFrame(log).to_csv(args.out / "evaluations.csv", index=False)
            if len(log) % 10 == 0:
                top = min(log, key=lambda row: row["loss"])
                print(f"{len(log)} points, best loss {top['loss']:.4f} (" +
                      ", ".join(f"{k} {top[f'{k}_error']:.4f}" for k in parts) + ")", flush=True)
            return loss

        rng = np.random.default_rng(args.seed)
        n = len(ranges)
        cube = (rng.permuted(np.tile(np.arange(args.n_search), (n, 1)), axis=1).T + rng.random((args.n_search, n)))
        defaults = {name: (spec["value"] if isinstance(spec, dict) and "value" in spec else spec)
                    for module in base.values() for name, spec in module.items() if name in ranges}
        points = [to_unit(defaults, ranges)] + list(cube / args.n_search)
        losses = [objective(u) for u in points]
        best_u, best_loss = nelder_mead(objective, points[int(np.argmin(losses))], max_evals=args.max_evals)
        best = from_unit(best_u, ranges)
        print("best", {k: round(v, 4) for k, v in best.items()}, f"loss {best_loss:.4f}", flush=True)

    offsets = problem.offsets
    if args.final_grid != args.grid:
        problem = Problem(load(args.final_grid), args.regions, cases, args.years, base, args.seed, weights,
                          args.smc_regions)
        problem.offsets = offsets
    print(f"multipliers on the {args.final_grid} grid:", flush=True)
    summary = problem.fit_offsets(best, args.final_steps, verbose=True)
    loss, parts = problem.loss(summary)

    for name, raster in problem.rasters().items():
        raster.to_netcdf(args.out / f"{name}.nc")
    table = problem.fit_table(summary)
    table.to_csv(args.out / "fit.csv", index=False)
    # The fitted world. Any spread between cells is added on top; the multipliers carry the differences
    # between regions, so with no spread the simulation reproduces the levels fitted here.
    start = grid.default_priors()
    if args.from_priors:
        start = config.merge_priors(start, yaml.safe_load(args.from_priors.read_text()))
    spread = {f"{name}.sd": args.within_region_sd for name in NO_SPREAD}
    overrides = as_overrides(start, {**fixed, **best, **spread})
    if args.from_priors:  # keep everything the given file set, with the spread on top
        given = yaml.safe_load(args.from_priors.read_text())
        overrides = {m: {**given.get(m, {}), **overrides.get(m, {})} for m in sorted(set(given) | set(overrides))}
    (args.out / "priors.yaml").write_text(
        f"# Calibrated by scripts/calibrate_grid.py to {args.cases.name}, {args.years[0]}-{args.years[1]}: loss "
        f"{loss:.4f} ({', '.join(f'{k} {v:.4f}' for k, v in parts.items())}). Over the grid defaults (grid_priors.yaml);\n"
        f"# use with --static habitat_multiplier=habitat_multiplier.nc smc_coverage=smc_coverage.nc.\n" + yaml.safe_dump(overrides, sort_keys=False))
    print(table[table["period"] == "mean"].round(3).to_string(index=False))
    print(f"loss {loss:.4f} (" + ", ".join(f"{k} {v:.4f}" for k, v in parts.items()) + ")")


if __name__ == "__main__":
    main()
