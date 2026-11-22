"""Command line.

``python -m malaria_sim worlds <covariates.csv> <polygons.geojson> <out_dir> [--priors FILE] [--n-worlds N]``
draws worlds from the priors (one per seed) and writes, for each, the simulated dataset with every module's
outputs as ``true_*`` columns (``world_<seed>.csv``), the drawn parameter values (``world_<seed>.yaml``) and a
checkpoint to continue it (``world_<seed>.npz``).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load
from .model import save_checkpoint, simulate_dataset
from .space import facility_coordinates


def _summary(world: dict) -> dict:
    """Scalars as numbers; per-facility values as their median and range."""
    summary = {}
    for name, value in sorted(world.items()):
        value = np.asarray(value)
        if value.ndim == 0:
            summary[name] = value.item()
        elif name.endswith((".own", ".spatial")):
            continue
        else:
            summary[name] = {"median": float(np.median(value)), "min": float(value.min()), "max": float(value.max())}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m malaria_sim")
    commands = parser.add_subparsers(dest="command", required=True)
    worlds = commands.add_parser("worlds", help="simulate several worlds drawn from the priors")
    worlds.add_argument("covariates")
    worlds.add_argument("polygons")
    worlds.add_argument("out_dir", type=Path)
    worlds.add_argument("--priors", help="YAML file of prior overrides, {module: {parameter: spec}}")
    worlds.add_argument("--n-worlds", type=int, default=1)
    worlds.add_argument("--seed", type=int, default=0, help="seed of the first world; the others follow")
    args = parser.parse_args()

    _, priors = load(priors_file=args.priors)
    df = pd.read_csv(args.covariates)
    coords = facility_coordinates(args.polygons)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.n_worlds):
        simulated, checkpoint = simulate_dataset(df, coords, priors, seed, truth=True)
        simulated.to_csv(args.out_dir / f"world_{seed}.csv", index=False)
        (args.out_dir / f"world_{seed}.yaml").write_text(yaml.safe_dump(_summary(checkpoint["world"]), sort_keys=False))
        save_checkpoint(checkpoint, args.out_dir / f"world_{seed}.npz")
        print(f"world {seed}: {simulated['disease_cases'].notna().sum()} reported values")


if __name__ == "__main__":
    main()
