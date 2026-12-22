"""Simulate daily gridded malaria from daily climate rasters and a population raster.

    uv run --extra grid python scripts/simulate_grid.py OUT.nc \\
        --rainfall chirps3_precipitation_daily.icechunk \\
        --temperature era5land_temperature_mean_daily_cds.icechunk \\
        --population SEN_2024_1km.nc --start 2022-01-01 --end 2026-09-30 --seed 1

Writes OUT.nc with daily ``prevalence``, ``incidence``, ``clinical_incidence`` and ``eir`` on the grid
(``--all`` adds every climate and intervention array), and OUT.npz, a checkpoint to continue the same world
(``--checkpoint``), and OUT.yaml with the priors used and the values drawn from them that are the same in
every cell.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from malaria_sim import config, grid, rasters
from malaria_sim.model import load_checkpoint, save_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="output file, .nc or .zarr")
    parser.add_argument("--rainfall", required=True, help="daily rainfall raster (mm a day): .icechunk, .zarr or .nc")
    parser.add_argument("--temperature", required=True, help="daily mean temperature raster (C)")
    parser.add_argument("--population", required=True, help="population raster (people per cell)")
    parser.add_argument("--rainfall-variable")
    parser.add_argument("--temperature-variable")
    parser.add_argument("--population-variable", default="pop_total")
    parser.add_argument("--grid", choices=("rainfall", "temperature"), default="rainfall",
                        help="simulate on this source's grid (default %(default)s)")
    parser.add_argument("--static", nargs="*", default=[], metavar="NAME=RASTER",
                        help="covariates constant in time: habitat_multiplier=... (from calibrate_grid.py), "
                             "smc_coverage=...")
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--start", help="first day, YYYY-MM-DD (default: the first day of the climate data)")
    parser.add_argument("--end", help="last day, YYYY-MM-DD (default: the last day of the climate data)")
    parser.add_argument("--min-population", type=float, default=1.0, help="simulate cells with at least this many people")
    parser.add_argument("--priors", help="priors file, {module: {parameter: spec}}, over the grid defaults")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="override parameters, e.g. larval_capacity=0.05 burn_in_years=10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="continue the world saved in this checkpoint (.npz)")
    parser.add_argument("--all", action="store_true", help="also write the climate and intervention arrays")
    args = parser.parse_args(argv)

    options = {"seed": args.seed}
    for item in args.set:
        name, _, value = item.partition("=")
        options[name] = yaml.safe_load(value)
    seed, priors = config.load(options, priors_file=args.priors, base=grid.default_priors())

    covariates = rasters.load(args.rainfall, args.temperature, args.population, start=args.start, end=args.end,
                              grid=args.grid, rainfall_variable=args.rainfall_variable,
                              temperature_variable=args.temperature_variable,
                              population_variable=args.population_variable,
                              bbox=tuple(args.bbox) if args.bbox else None,
                              static=dict(item.split("=", 1) for item in args.static))
    checkpoint = load_checkpoint(args.checkpoint) if args.checkpoint else None
    simulated, new_checkpoint = grid.run(covariates, priors, seed, checkpoint,
                                         variables="all" if args.all else grid.OUTPUTS,
                                         min_population=args.min_population)
    simulated.attrs.update({"seed": seed, "sources": covariates.attrs["sources"]})
    simulated.attrs["cell_km"] = list(simulated.attrs["cell_km"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".zarr":
        simulated.to_zarr(args.out, mode="w")
    else:
        encoding = {name: {"zlib": True, "complevel": 4} for name in simulated.data_vars}
        simulated.to_netcdf(args.out, engine="h5netcdf", encoding=encoding)
    save_checkpoint(new_checkpoint, args.out.with_suffix(".npz"))
    drawn = {name: float(np.asarray(value)) for name, value in new_checkpoint["world"].items() if np.size(value) == 1}
    args.out.with_suffix(".yaml").write_text(yaml.safe_dump({"seed": seed, "drawn": drawn, "priors": priors}, sort_keys=False))

    weighted = grid.population_weighted(simulated)
    n_cells = int(simulated["population"].notnull().sum())
    print(f"{n_cells} cells, {simulated.sizes['time']} days; population-weighted prevalence "
          f"{float(weighted.min()):.3f}-{float(weighted.max()):.3f} (mean {float(weighted.mean()):.3f}); "
          f"wrote {args.out}")


if __name__ == "__main__":
    main()
