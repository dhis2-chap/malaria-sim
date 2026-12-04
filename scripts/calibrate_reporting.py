"""Calibrate reporting on facility data without climate, by ABC on the summary statistics.

``data`` has ``location``, ``time_period`` and ``disease_cases``; ``parents`` has ``location`` and ``parent``.
Simulations use the latent pipeline with the parents' curves taken from the observed parent totals, so only the
facilities' levels and the reporting and noise parameters are estimated. ``--settings`` names what is estimated
(default ``examples/reporting_calibration.yaml``). A settings file may also start from another priors file
(``base_priors``), simulate the parametric curve instead of the observed one (``curve: parametric``) and list
the statistics of the distance (``include``), as ``examples/curve_calibration.yaml`` does to fit the season and
the anomalies of the parents' curves once reporting is calibrated.

Writes to ``out_dir``:

- ``posterior.csv``: the kept parameter sets of the last round with their weights and distances;
- ``parameters.csv``: weighted median and 90% interval of each parameter, beside its range;
- ``posterior.yaml``: the medians as a priors file, ``{module: {parameter: spec}}``, for ``--priors`` elsewhere;
- ``fit_calibration.csv``: observed statistics beside those of simulations from the posterior;
- ``fit_test.csv``: the same on the periods of ``--test``, which the calibration did not see. The simulations
  run over both parts in one go, so facilities enter the test periods in whatever state they reached.

``--truth`` names monthly totals by parent that are closer to the true counts than the facilities' reports
(``location`` the parent, ``time_period`` ``YYYY-MM``, ``disease_cases``; weekly ``data`` only). The parents'
curves are then taken from them instead of from the facilities' totals, and the statistics gain how the reported
totals compare with the true ones (``gap_*``) and the true curves' season and anomalies (``truth_*``), see
``summary.truth_summary``. In a simulation the true count is ``steady_reported``.
"""

import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from malaria_sim.calibration import abc_smc, as_overrides, distances, from_unit, weighted_quantile, with_values
from malaria_sim.config import apply_options, default_priors, merge_priors

ROOT = Path(__file__).parents[1]
_WORK: dict = {}


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"location": str, "time_period": str})


def truth_grid(truth_path: str, parents: dict[str, str], periods: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The months ``periods`` cover, each week's share in them, and the true totals ``(parents, months)`` with
    NaN where they are missing. Parents are in the order of ``summary.facility_grid``."""
    from malaria_sim.summary import month_shares

    months, share = month_shares(periods)
    truth = read(truth_path).pivot(index="location", columns="time_period", values="disease_cases")
    return months, share, truth.reindex(index=sorted(set(parents.values())), columns=months).to_numpy(float)


def truth_stats(df: pd.DataFrame, parents: dict[str, str], truth_path: str, simulated: bool) -> dict[str, float]:
    """``summary.truth_summary`` of ``df``'s periods: the facilities' totals against the true monthly totals,
    which for a simulation are its own ``true_steady_reported``."""
    from malaria_sim.summary import facility_grid, parent_totals, truth_summary

    cases, parent, _, periods = facility_grid(df, parents)
    months, share, truth = truth_grid(truth_path, parents, periods)
    reported = parent_totals(cases, parent) @ share.T
    known = np.isfinite(truth)
    if simulated:
        steady, _, _, _ = facility_grid(df.assign(disease_cases=df["true_steady_reported"]), parents)
        truth = parent_totals(steady, parent) @ share.T
    else:
        truth = np.where(known, truth, reported)  # a missing month: what the facilities reported
    return truth_summary(reported, truth, months, known)


def truth_shape(df: pd.DataFrame, parents: dict[str, str], truth_path: str, window: int = 5) -> pd.DataFrame:
    """``df`` with ``incidence_shape`` from the true monthly totals, spread evenly over each month's weeks and
    smoothed over ``window`` weeks; a missing month takes what the facilities reported."""
    from malaria_sim.summary import facility_grid, parent_totals

    cases, parent, locations, periods = facility_grid(df, parents)
    reported = parent_totals(cases, parent)
    months, share, truth = truth_grid(truth_path, parents, periods)
    truth = np.where(np.isfinite(truth), truth, reported @ share.T)
    weekly = reported.copy()  # weeks in months the data does not cover keep the reported totals
    covered = share.sum(axis=0) > 0.5
    weekly[:, covered] = ((truth / share.sum(axis=1)) @ share)[:, covered] / share.sum(axis=0)[covered]
    kernel = np.ones(window) / window
    padded = np.pad(weekly, ((0, 0), (window // 2, window - 1 - window // 2)), mode="edge")
    smooth = np.stack([np.convolve(row, kernel, mode="valid") for row in padded])
    shape = pd.DataFrame(smooth[parent], index=locations, columns=periods).rename_axis("location").reset_index()
    shape = shape.melt(id_vars="location", var_name="time_period", value_name="incidence_shape")
    return df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str)).merge(
        shape, on=["location", "time_period"])


def _start(data_paths: list[str], parents_path: str, settings: dict, truth_path: str | None = None) -> None:
    """Load the data once in each worker."""
    from malaria_sim.summary import parent_shape

    df = pd.concat([read(path) for path in data_paths])
    mapping = pd.read_csv(parents_path, dtype=str)
    parents = dict(zip(mapping["location"], mapping["parent"]))
    priors = default_priors()
    if settings.get("base_priors"):  # a priors file, such as an earlier calibration's posterior.yaml
        priors = merge_priors(priors, yaml.safe_load((ROOT / settings["base_priors"]).read_text()))
    observed_curve = settings.get("curve", "observed") == "observed"
    _WORK.update(
        frame=((truth_shape(df, parents, truth_path) if truth_path else parent_shape(df, parents)) if observed_curve
               else df).drop(columns="disease_cases"), parents=parents, truth=truth_path,
        priors=apply_options(priors, settings.get("fixed", {})), ranges=settings["ranges"],
        windows=[sorted(read(path)["time_period"].unique()) for path in data_paths],
    )


def _simulate(task: tuple[np.ndarray, int]) -> list[dict]:
    """Summary statistics of one simulation, for each of the data files' periods."""
    from malaria_sim.model import simulate_dataset
    from malaria_sim.modules import LATENT_PIPELINE
    from malaria_sim.summary import summarise

    point, seed = task
    priors = with_values(_WORK["priors"], from_unit(point, _WORK["ranges"]))
    truth = _WORK["truth"]
    simulated, _ = simulate_dataset(_WORK["frame"], None, priors, seed, pipeline=LATENT_PIPELINE, parents=_WORK["parents"],
                                    truth=bool(truth))
    out = []
    for periods in _WORK["windows"]:
        part = simulated[simulated["time_period"].isin(periods)]
        out.append({**summarise(part, _WORK["parents"]), **(truth_stats(part, _WORK["parents"], truth, True) if truth else {})})
    return out


def fit_table(observed: dict, simulated: list[dict], scale: dict) -> pd.DataFrame:
    """Observed beside simulated; ``misfit`` is their difference in units of the statistic's spread over the
    ranges, the unit of the distance (empty for statistics left out of it)."""
    sims = pd.DataFrame(simulated)
    table = pd.DataFrame({"observed": pd.Series(observed), "simulated_median": sims.median(),
                          "simulated_q05": sims.quantile(0.05), "simulated_q95": sims.quantile(0.95)})
    table["misfit"] = (table["simulated_median"] - table["observed"]) / pd.Series(scale)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("parents")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--test", help="held-out periods of the same facilities, to check the fit on")
    parser.add_argument("--truth", help="monthly totals by parent that are closer to the true counts (weekly data only)")
    parser.add_argument("--settings", default=ROOT / "examples" / "reporting_calibration.yaml")
    parser.add_argument("--n-particles", type=int, default=1000, help="simulations per batch; a round runs up to four")
    parser.add_argument("--n-rounds", type=int, default=8, help="each round halves the accepted distance range")
    parser.add_argument("--keep", type=float, default=0.25, help="share of a batch that is the number of simulations to keep")
    parser.add_argument("--n-check", type=int, default=100, help="posterior simulations for the fit tables")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from malaria_sim.summary import summarise

    settings = yaml.safe_load(Path(args.settings).read_text())
    ranges = settings["ranges"]
    mapping = pd.read_csv(args.parents, dtype=str)
    parents = dict(zip(mapping["location"], mapping["parent"]))
    def observe(path) -> dict:
        return {**summarise(read(path), parents), **(truth_stats(read(path), parents, args.truth, False) if args.truth else {})}

    observed = observe(args.data)
    names = settings.get("include") or [name for name in observed if name not in set(settings.get("exclude", []))]
    target = np.array([observed[name] for name in names])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, _start, ([args.data], args.parents, settings, args.truth)) as pool:
        def simulate(points: np.ndarray, first_seed: int) -> np.ndarray:
            results = pool.map(_simulate, [(point, first_seed + i) for i, point in enumerate(points)], chunksize=8)
            return np.array([[stats[0][name] for name in names] for stats in results])

        def report(round_: int, threshold: float, n_kept: int, n_simulated: int) -> None:
            print(f"round {round_}: {n_kept} simulations within distance {threshold:.3f} ({n_simulated} run so far)", flush=True)

        result = abc_smc(simulate, target, len(ranges), args.n_particles, args.n_rounds, args.keep, args.seed, report)

    points, weights = result["points"], result["weights"]
    values = pd.DataFrame([from_unit(point, ranges) for point in points])
    values.assign(weight=weights, distance=result["distance"]).to_csv(args.out_dir / "posterior.csv", index=False)
    summary = pd.DataFrame({
        "median": {name: weighted_quantile(values[name].to_numpy(), weights, 0.5) for name in ranges},
        "q05": {name: weighted_quantile(values[name].to_numpy(), weights, 0.05) for name in ranges},
        "q95": {name: weighted_quantile(values[name].to_numpy(), weights, 0.95) for name in ranges},
        "range_low": {name: spec["low"] for name, spec in ranges.items()},
        "range_high": {name: spec["high"] for name, spec in ranges.items()},
    })
    summary.to_csv(args.out_dir / "parameters.csv", index_label="parameter")
    print(summary.to_string(float_format="{:.4g}".format))
    medians = {**settings.get("fixed", {}), **summary["median"].to_dict()}
    (args.out_dir / "posterior.yaml").write_text(yaml.safe_dump(as_overrides(default_priors(), medians), sort_keys=False))

    # Simulate from the posterior over all the periods and compare, on the calibration periods and the test ones.
    rng = np.random.default_rng(args.seed)
    draws = points[rng.choice(len(points), size=args.n_check, p=weights)]
    paths = [args.data] + ([args.test] if args.test else [])
    with context.Pool(args.workers, _start, (paths, args.parents, settings, args.truth)) as pool:
        checks = pool.map(_simulate, [(point, 10**6 + i) for i, point in enumerate(draws)], chunksize=4)
    for index, (label, path) in enumerate(zip(("calibration", "test"), paths)):
        seen = observed if index == 0 else observe(path)
        table = fit_table(seen, [stats[index] for stats in checks], dict(zip(names, result["scale"])))
        table.to_csv(args.out_dir / f"fit_{label}.csv", index_label="statistic")
        sims = np.array([[stats[index][name] for name in names] for stats in checks])
        typical = np.median(distances(sims, np.array([seen[name] for name in names]), result["scale"]))
        print(f"\n{label} periods: median distance {typical:.3f}")
        print(table.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
