"""Put the MAP GeoTIFFs from ``fetch_covariates.py`` on a simulation grid, standardised, as one NetCDF.

    uv run --extra grid python scripts/build_covariates.py ~/Data/CH/map-covariates covariates.nc \\
        --grid output/grid_senegal/run5/habitat_multiplier.nc \\
        --population ~/Data/CH/ogs-senegal/cache/population/SEN_2024_1km.nc

Each layer is interpolated to the grid, then standardised to mean 0 and sd 1 **over the populated cells,
weighted by population**, because that is the set the model simulates and the set a coefficient has to make
sense over: standardising over all land would let the empty north set the scale. Cells the layer does not cover
are filled with the mean, which is 0 after standardising, so a gap neither raises nor lowers the habitat there.

The output is a dataset of (y, x) arrays named for the covariate, ready for ``simulate_grid.py --static`` or
``calibrate_grid.py``. Only the names in ``dynamics.HABITAT_COVARIATES`` are read by the model; the rest are
written too, so they can be inspected and promoted later.
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from malaria_sim import rasters

NODATA_BELOW = -9000.0  # MAP writes -9999 and float32 minimum as no data


def read_geotiff(path: Path) -> xr.DataArray:
    """The first band of a GeoTIFF, with coordinates from its ModelTransformation tag."""
    import tifffile

    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        transform = page.tags["ModelTransformationTag"].value
        values = page.asarray().astype(float)
    if values.ndim == 3:
        values = values[..., 0]
    dx, dy, x0, y0 = transform[0], transform[5], transform[3], transform[7]
    y = y0 + dy * (np.arange(values.shape[0]) + 0.5)
    x = x0 + dx * (np.arange(values.shape[1]) + 0.5)
    return xr.DataArray(np.where(values <= NODATA_BELOW, np.nan, values), dims=("y", "x"), coords={"y": y, "x": x})


def standardise(values: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``values`` as z-scores about their population-weighted mean and sd over the cells that have both, with
    the cells that have no value set to the mean (0). Returns the z-scores, the mean and the sd."""
    usable = np.isfinite(values) & (weight > 0)
    if not usable.any():
        raise ValueError("the layer covers none of the populated cells")
    w = weight[usable]
    mean = float(np.average(values[usable], weights=w))
    sd = float(np.sqrt(np.average((values[usable] - mean) ** 2, weights=w)))
    if sd <= 0:
        return np.zeros_like(values), mean, 0.0
    return np.where(np.isfinite(values), (values - mean) / sd, 0.0), mean, sd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="directory of GeoTIFFs from fetch_covariates.py")
    parser.add_argument("out", type=Path, help="NetCDF to write")
    parser.add_argument("--grid", type=Path, required=True, help="a raster whose y and x are the target grid")
    parser.add_argument("--population", type=Path, required=True, help="population raster, for the weighting")
    parser.add_argument("--population-variable", default="pop_total")
    parser.add_argument("--keep-raw", action="store_true", help="also write each layer before standardising")
    args = parser.parse_args(argv)

    target = xr.open_dataarray(args.grid) if args.grid.suffix == ".nc" else rasters.open_raster(args.grid)
    if isinstance(target, xr.Dataset):
        target = target[next(iter(target.data_vars))]
    y, x = target["y"].values, target["x"].values

    population = rasters.open_raster(args.population, args.population_variable).load()
    if "time" in population.dims:
        population = population.isel(time=-1)
    weight = np.nan_to_num(rasters.regrid(population, y, x, "sum"))

    data, report = {}, []
    for path in sorted(args.source.glob("*.tif")):
        layer = read_geotiff(path)
        values = rasters.regrid(layer.load(), y, x, "mean")
        z, mean, sd = standardise(values, weight)
        data[path.stem] = (("y", "x"), z.astype(np.float32))
        if args.keep_raw:
            data[f"{path.stem}_raw"] = (("y", "x"), values.astype(np.float32))
        covered = float(np.average(np.isfinite(values), weights=np.maximum(weight, 0)) * 100)
        report.append((path.stem, mean, sd, covered))
        print(f"{path.stem:20} mean {mean:9.3f}  sd {sd:8.3f}  covers {covered:5.1f}% of people", flush=True)

    if not data:
        raise SystemExit(f"no .tif files in {args.source}")
    dataset = xr.Dataset(data, coords={"y": y, "x": x},
                         attrs={"source": str(args.source),
                                "standardised": "z-scores about the population-weighted mean and sd; "
                                                "cells the layer does not cover are 0 (the mean)"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(args.out)
    print(f"\n{len(report)} covariates on a {len(y)} by {len(x)} grid, in {args.out}")


if __name__ == "__main__":
    main()
