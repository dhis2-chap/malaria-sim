"""Export a gridded simulation to an Open Geo Service instance, so it can be viewed on its map.

Open Geo Service (``open-climate-service``) ingests a raster dataset through a *streaming plugin* named by a
*dataset template* in the instance's ``plugins/rasters/``. An instance that already reads downloaded daily grids
from ``cache/<folder>/YYYY-MM.nc`` (the ``CachedDailyPlugin`` of the Senegal instance) can read a simulated
variable the same way, so this script writes only data and a template, and adds no plugin:

1. one NetCDF a month in ``<instance>/cache/<folder>/YYYY-MM.nc``, with the variable on dimensions (t, y, x);
2. ``<instance>/plugins/rasters/<id>.yaml``, the dataset template, unless it is already there (``--force``
   rewrites it).

Then ingest it (the instance must be running, and ``simulated.py`` beside the template is not needed):

    curl -s -X POST localhost:9000/ingestions -H 'content-type: application/json' \\
        -d '{"dataset_id": "malaria_prevalence_simulated", "start": "2022-01-01", "end": "2026-09-30"}'

and open the instance's map. ``--dataset-id`` names the data source, ``--variable`` the array to take from the
simulation (``prevalence`` by default, written as a percentage so the map reads in percent).

    uv run --extra grid --group dev python scripts/export_ogs.py output/grid_senegal/run4/world_1.nc \\
        ~/Data/CH/ogs-senegal
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

TEMPLATE = {
    "name": "Simulated malaria prevalence",
    "short_name": "Prevalence",
    "description": "Share of people infected with P. falciparum, simulated per grid cell and day by malaria-sim "
                   "from rainfall, temperature and population. Not a measurement.",
    "period_type": "daily",
    "sync": {"kind": "temporal", "execution": "append"},
    "units": "%",
    "cell_methods": "time: point",
    "source": "malaria-sim",
    "source_url": "https://github.com/dhis2-chap/malaria-sim",
    "display": {"colormap": "reds"},  # range is computed from the data, see display_range
}
# How to turn the simulation's units into the template's, per variable.
SCALE = {"prevalence": (100.0, "%", "Share of people infected with P. falciparum, as a percentage.")}


def months(time: pd.DatetimeIndex) -> list[str]:
    return sorted({t.strftime("%Y-%m") for t in time})


def write_cache(simulated: xr.Dataset, variable: str, folder: Path, scale: float) -> list[str]:
    """One file a month, (t, y, x); returns the months written."""
    folder.mkdir(parents=True, exist_ok=True)
    time = pd.DatetimeIndex(simulated["time"].values)
    written = []
    for month in months(time):
        chunk = simulated[[variable]].isel(time=np.flatnonzero(time.strftime("%Y-%m") == month))
        days = pd.DatetimeIndex(chunk["time"].values)
        expected = pd.Period(month).days_in_month
        if len(days) != expected:
            print(f"  {month}: {len(days)} of {expected} days, skipped (the plugin expects whole months)")
            continue
        chunk = (chunk * scale).rename({"time": "t"})
        chunk[variable] = chunk[variable].astype("float32")
        # Drop the simulation's attributes: they name local paths, and this file's metadata is published.
        chunk.attrs = {"source": "malaria-sim", "variable": variable}
        chunk.to_netcdf(folder / f"{month}.nc", engine="h5netcdf")
        written.append(month)
    return written


def display_range(values: np.ndarray, scale: float) -> list[float]:
    """Nought to the 90th percentile.

    Linear rescale is all the service's render definition supports, and prevalence is very skewed, so scaling to
    the maximum would leave most of the map blank. At the 90th percentile the season's peaks saturate and the
    rest of the map stays legible.
    """
    finite = values[np.isfinite(values)]
    top = float(np.percentile(finite, 90)) * scale if finite.size else 1.0
    return [0.0, round(max(top, 1e-6), 1)]


def template_for(dataset_id: str, variable: str, folder: str, simulated: xr.Dataset, units: str,
                 description: str, scale: float = 1.0) -> list[dict]:
    time = pd.DatetimeIndex(simulated["time"].values)
    y, x = simulated["y"].values, simulated["x"].values
    bbox = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    # ``variable`` at the top level names the array in the store; the service requires it when publishing.
    entry = {"id": dataset_id, **TEMPLATE, "variable": variable}
    entry["units"] = units
    entry["description"] = description + " Simulated by malaria-sim from rainfall, temperature and " \
                                         "population; not a measurement."
    entry["display"] = {**entry["display"], "range": display_range(simulated[variable].values, scale)}
    entry["extents"] = {"spatial": {"bbox": bbox},
                        "temporal": {"begin": time[0].strftime("%Y-%m-%d"), "resolution": "P1D"}}
    entry["ingestion"] = {"plugin": "rasters.cached.CachedDailyPlugin",
                          "params": {"folder": folder, "variable": variable}}
    return [entry]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("simulation", type=Path, help="a .nc or .zarr from simulate_grid.py")
    parser.add_argument("instance", type=Path, help="the Open Geo Service instance directory (holds climate-service.yaml)")
    parser.add_argument("--variable", default="prevalence", help="array to export (default %(default)s)")
    parser.add_argument("--dataset-id", help="id of the data source (default malaria_<variable>_simulated)")
    parser.add_argument("--folder", help="cache folder name under <instance>/cache (default the variable)")
    parser.add_argument("--force", action="store_true", help="rewrite the dataset template if it already exists")
    args = parser.parse_args(argv)

    if not (args.instance / "climate-service.yaml").exists():
        raise SystemExit(f"{args.instance} has no climate-service.yaml; give the instance directory")
    dataset_id = args.dataset_id or f"malaria_{args.variable}_simulated"
    folder = args.folder or args.variable
    simulated = xr.open_zarr(args.simulation) if args.simulation.suffix == ".zarr" else xr.open_dataset(args.simulation)
    if args.variable not in simulated:
        raise SystemExit(f"{args.simulation} has no {args.variable!r}; it has {sorted(simulated.data_vars)}")
    scale, units, description = SCALE.get(args.variable, (1.0, "1", f"{args.variable.replace('_', ' ').capitalize()}."))

    print(f"writing {args.variable} to {args.instance / 'cache' / folder}")
    written = write_cache(simulated, args.variable, args.instance / "cache" / folder, scale)
    print(f"  {len(written)} months, {written[0]} to {written[-1]}" if written else "  nothing written")

    path = args.instance / "plugins" / "rasters" / f"{dataset_id}.yaml"
    if path.exists() and not args.force:
        print(f"{path} is already there, kept (--force to rewrite)")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(
            template_for(dataset_id, args.variable, folder, simulated, units, description, scale),
            sort_keys=False, allow_unicode=True, default_flow_style=False))
        print(f"wrote {path}")
    first, last = (pd.DatetimeIndex(simulated["time"].values)[i].strftime("%Y-%m-%d") for i in (0, -1))
    print("\nrestart the instance so it picks up the template, then ingest:\n"
          f"  curl -s -X POST localhost:9000/ingestions -H 'content-type: application/json' \\\n"
          f"      -d '{{\"dataset_id\": \"{dataset_id}\", \"start\": \"{first}\", \"end\": \"{last}\"}}'")


if __name__ == "__main__":
    main()
