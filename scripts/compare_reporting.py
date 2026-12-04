"""Compare the reporting summary statistics of observed data with simulations from the latent pipeline.

``data`` has ``location``, ``time_period`` and ``disease_cases``; ``parents`` has ``location`` and ``parent``.
Each simulated world is drawn from the priors (``--priors`` for overrides) on the same facilities and periods.
With ``--observed-shape`` the parents' curves are taken from the observed parent totals instead of the
parametric season and anomalies.
"""

import argparse

import numpy as np
import pandas as pd

from malaria_sim.config import load
from malaria_sim.model import simulate_dataset
from malaria_sim.modules import LATENT_PIPELINE
from malaria_sim.summary import parent_shape, summarise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("parents")
    parser.add_argument("--priors", help="YAML file of prior overrides, {module: {parameter: spec}}")
    parser.add_argument("--n-worlds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observed-shape", action="store_true")
    parser.add_argument("--out", help="write the table to this CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.data, dtype={"location": str, "time_period": str})
    mapping = pd.read_csv(args.parents, dtype=str)
    parents = dict(zip(mapping["location"], mapping["parent"]))
    _, priors = load(priors_file=args.priors)

    table = {"observed": summarise(df, parents)}
    frame = df.drop(columns="disease_cases")
    if args.observed_shape:
        frame = parent_shape(df, parents).drop(columns="disease_cases")
    for seed in range(args.seed, args.seed + args.n_worlds):
        simulated, _ = simulate_dataset(frame, None, priors, seed, pipeline=LATENT_PIPELINE, parents=parents)
        table[f"world_{seed}"] = summarise(simulated, parents)
    table = pd.DataFrame(table)
    worlds = table.drop(columns="observed")
    table["simulated_mean"] = worlds.mean(axis=1)
    table["simulated_sd"] = worlds.std(axis=1) if args.n_worlds > 1 else np.nan
    print(table.to_string(float_format="{:.3f}".format))
    if args.out:
        table.to_csv(args.out, index_label="statistic")


if __name__ == "__main__":
    main()
