"""Gridded covariates: daily climate rasters and a population raster, put on one grid.

The grid simulator (``malaria_sim.grid``) needs daily ``rainfall`` (mm a day) and ``mean_temperature`` (C), and
``population``, all on the same regular latitude-longitude grid. The sources usually come at different
resolutions (for example CHIRPS rainfall at 0.05 degrees, ERA5-Land temperature at 0.1 degrees and WorldPop at
1 km), so ``load`` puts them all on the grid of one of them:

- a source coarser than the grid is interpolated bilinearly between its cell centres, after filling its missing
  cells (sea, outside the country) from their nearest neighbours, so coastal cells get a value;
- a source finer than the grid is averaged (climate) or summed (population) over the source cells whose centres
  fall in each grid cell.

The population raster also says how urban each cell is: its pixels are classified by the GHSL Degree of
Urbanisation rules (``degree_of_urbanisation``), which are defined on a 1 km population grid, so no other
source is needed.

Rasters are read from Icechunk repositories (``*.icechunk``, branch ``main``), Zarr stores (``*.zarr``) or
netCDF files, with dimensions time (``t`` or ``time``), ``y`` or ``lat``, and ``x`` or ``lon``. Only scipy-free
numpy is used for the resampling.

    from malaria_sim import rasters
    ds = rasters.load(rainfall="chirps.icechunk", temperature="era5land.icechunk", population="pop.nc",
                      start="2022-01-01", end="2023-12-31")
"""

from pathlib import Path

import numpy as np
import xarray as xr

KM_PER_DEGREE = 111.32
DIM_NAMES = {"t": "time", "lat": "y", "latitude": "y", "lon": "x", "longitude": "x"}


def open_raster(path: str | Path, variable: str | None = None) -> xr.DataArray:
    """One variable of a raster store, with dimensions (time, y, x) or (y, x), y from north to south."""
    path = Path(path)
    if path.suffix == ".icechunk":
        import icechunk

        repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
        ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
    elif path.suffix == ".zarr":
        ds = xr.open_zarr(path)
    else:
        ds = xr.open_dataset(path)
    ds = ds.rename({old: new for old, new in DIM_NAMES.items() if old in ds.dims})
    if variable is None:
        if len(ds.data_vars) != 1:
            raise ValueError(f"{path} has variables {sorted(ds.data_vars)}; name the one to use")
        variable = next(iter(ds.data_vars))
    return ds[variable].sortby("y", ascending=False).sortby("x")


def spacing(values: np.ndarray, axis: str) -> float:
    """Distance between neighbouring cell centres, in degrees."""
    if len(values) < 2:
        raise ValueError(f"a grid needs at least two cells along {axis}; got {len(values)} (too small a bbox?)")
    return float(abs(np.diff(values).mean()))


def resolution(da: xr.DataArray) -> tuple[float, float]:
    """Cell size in degrees, (y, x)."""
    return spacing(da["y"].values, "y"), spacing(da["x"].values, "x")


def cell_km(y: np.ndarray, dy: float, dx: float) -> tuple[float, float]:
    """Size in km of a grid cell (north-south, east-west) at the grid's mean latitude."""
    return dy * KM_PER_DEGREE, dx * KM_PER_DEGREE * float(np.cos(np.deg2rad(np.mean(y))))


def relative_humidity(temperature: np.ndarray, dew_point: np.ndarray) -> np.ndarray:
    """Relative humidity as a share (0 to 1) from air temperature and dew point in degrees C (Magnus formula).
    From daily means it is a little above the mean of the day's humidity."""
    def vapour(t):
        return np.exp(17.625 * t / (243.04 + t))

    return np.clip(vapour(np.asarray(dew_point, dtype=float)) / vapour(np.asarray(temperature, dtype=float)), 0.0, 1.0)


def fill_nearest(values: np.ndarray, max_steps: int = 50) -> np.ndarray:
    """Fill cells that are missing at every time with the mean of their filled neighbours, growing outward one
    cell a step, so a missing cell takes the value of the nearest cells that have one. ``values`` is (..., y, x)."""
    values = np.array(values, dtype=float)
    missing = np.isnan(values).reshape(-1, *values.shape[-2:]).all(axis=0)
    for _ in range(max_steps):
        if not missing.any():
            break
        padded = np.pad(values, [(0, 0)] * (values.ndim - 2) + [(1, 1), (1, 1)], constant_values=np.nan)
        neighbours = np.stack([padded[..., 1 + dy: padded.shape[-2] - 1 + dy, 1 + dx: padded.shape[-1] - 1 + dx]
                               for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))])
        count = np.isfinite(neighbours).sum(axis=0)
        mean = np.nansum(neighbours, axis=0) / np.maximum(count, 1)
        grow = missing & (count > 0).reshape(-1, *values.shape[-2:]).any(axis=0)
        values[..., grow] = mean[..., grow]
        missing &= ~grow
    return values


def _fractional_index(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Position of each target coordinate along the source coordinates, in cells (clamped to the edges)."""
    order = np.argsort(source)
    return np.interp(target, source[order], order.astype(float))


def bilinear(da: xr.DataArray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Interpolate ``da`` (..., y, x) to the cell centres ``y`` by ``x``, bilinearly."""
    values = fill_nearest(da.values)
    fy, fx = _fractional_index(da["y"].values, y), _fractional_index(da["x"].values, x)
    y0 = np.clip(np.floor(fy).astype(int), 0, da.sizes["y"] - 2) if da.sizes["y"] > 1 else np.zeros(len(y), int)
    x0 = np.clip(np.floor(fx).astype(int), 0, da.sizes["x"] - 2) if da.sizes["x"] > 1 else np.zeros(len(x), int)
    wy, wx = (fy - y0)[:, None], (fx - x0)[None, :]
    y1, x1 = np.minimum(y0 + 1, da.sizes["y"] - 1), np.minimum(x0 + 1, da.sizes["x"] - 1)
    corner = lambda yi, xi: values[..., yi[:, None], xi[None, :]]
    return ((1 - wy) * (1 - wx) * corner(y0, x0) + (1 - wy) * wx * corner(y0, x1)
            + wy * (1 - wx) * corner(y1, x0) + wy * wx * corner(y1, x1))


def aggregate(da: xr.DataArray, y: np.ndarray, x: np.ndarray, how: str) -> np.ndarray:
    """Sum or average ``da`` (..., y, x) over the source cells whose centres fall in each target cell. A target
    cell with no source values gets NaN (``mean``) or 0 (``sum``)."""
    dy, dx = spacing(y, "y"), spacing(x, "x")
    rows = np.floor((y[0] + dy / 2 - da["y"].values) / dy).astype(int)
    cols = np.floor((da["x"].values - (x[0] - dx / 2)) / dx).astype(int)
    row, col = np.meshgrid(rows, cols, indexing="ij")
    inside = (row >= 0) & (row < len(y)) & (col >= 0) & (col < len(x))
    index = (row * len(x) + col)[inside]
    values = da.values.reshape(-1, da.sizes["y"] * da.sizes["x"])[:, inside.reshape(-1)]
    finite = np.isfinite(values)
    total = np.zeros((values.shape[0], len(y) * len(x)))
    count = np.zeros_like(total)
    np.add.at(total, (slice(None), index), np.where(finite, values, 0.0))
    np.add.at(count, (slice(None), index), finite)
    out = total if how == "sum" else np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out.reshape(*da.shape[:-2], len(y), len(x))


def regrid(da: xr.DataArray, y: np.ndarray, x: np.ndarray, how: str = "mean") -> np.ndarray:
    """Put ``da`` on the cell centres ``y`` by ``x``: aggregated (``how``: ``mean`` or ``sum``) if it is finer
    than the target, interpolated if not."""
    finer = np.prod(resolution(da)) < 0.5 * spacing(y, "y") * spacing(x, "x")
    if finer or how == "sum":
        return aggregate(da, y, x, how)
    return bilinear(da, y, x)


URBAN_CENTRE, URBAN_CLUSTER, RURAL = 2, 1, 0
# Value of a static covariate in a cell its raster does not cover. The intervention coverages fill with 0 (no
# programme where there is no data); a dataset that leaves the covariate out entirely keeps the sampled parameter.
STATIC_FILL = {"habitat_multiplier": 1.0, "smc_coverage": 0.0, "itn_coverage": 0.0, "irs_coverage": 0.0}


def _clusters(flagged: np.ndarray, diagonal: bool) -> np.ndarray:
    """Label the connected groups of flagged pixels (4-connected, or 8 with ``diagonal``); 0 is unflagged."""
    labels = np.zeros(flagged.shape, dtype=int)
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diagonal else [])
    n_rows, n_cols = flagged.shape
    current = 0
    for start in zip(*np.nonzero(flagged)):
        if labels[start]:
            continue
        current += 1
        labels[start] = current
        stack = [start]
        while stack:
            r, c = stack.pop()
            for dr, dc in steps:
                rr, cc = r + dr, c + dc
                if 0 <= rr < n_rows and 0 <= cc < n_cols and flagged[rr, cc] and not labels[rr, cc]:
                    labels[rr, cc] = current
                    stack.append((rr, cc))
    return labels


def degree_of_urbanisation(population: xr.DataArray) -> np.ndarray:
    """Classify the pixels of a population raster of about 1 km by the GHSL Degree of Urbanisation (stage I,
    Dijkstra et al. 2021; the method of the GHS-SMOD layer), without its gap filling and smoothing:

    - urban centre: 4-connected pixels of at least 1,500 people per km2 that hold 50,000 people or more;
    - urban cluster: other 8-connected pixels of at least 300 people per km2 that hold 5,000 or more;
    - rural: the rest.

    Returns ``URBAN_CENTRE``, ``URBAN_CLUSTER`` or ``RURAL`` per pixel."""
    dy, dx = resolution(population)
    rows_km = dy * KM_PER_DEGREE
    cols_km = dx * KM_PER_DEGREE * np.cos(np.deg2rad(population["y"].values))
    people = np.nan_to_num(population.values.astype(float))
    density = people / (rows_km * cols_km)[:, None]
    classes = np.full(people.shape, RURAL, dtype=np.int8)
    for threshold, minimum, diagonal, label in ((1500, 50_000, False, URBAN_CENTRE), (300, 5_000, True, URBAN_CLUSTER)):
        labels = _clusters((density >= threshold) & (classes == RURAL), diagonal)
        totals = np.bincount(labels.ravel(), weights=people.ravel())
        keep = totals >= minimum
        keep[0] = False
        classes[keep[labels]] = label
    return classes


def load(rainfall: str | Path, temperature: str | Path, population: str | Path, *, start: str | None = None,
         end: str | None = None, grid: str = "rainfall", rainfall_variable: str | None = None,
         temperature_variable: str | None = None, population_variable: str = "pop_total",
         bbox: tuple[float, float, float, float] | None = None,
         static: dict[str, str | Path] | None = None) -> xr.Dataset:
    """Daily rainfall and mean temperature, and population, on the grid of ``grid`` (``rainfall`` or
    ``temperature``), from ``start`` to ``end`` (inclusive ISO dates; default the days both climate sources have).

    Returns a dataset with ``rainfall`` and ``mean_temperature`` (time, y, x), ``population`` (y, x), the share
    of each cell's people in urban centres ``urban_share`` and in smaller urban clusters ``periurban_share``
    (``degree_of_urbanisation`` on the population raster), and attribute ``cell_km`` (north-south, east-west).
    ``static`` adds covariates that do not change in time, ``{name: raster}`` (y, x), interpolated to the grid and
    ``STATIC_FILL[name]`` where the raster has no value: ``habitat_multiplier`` (larval habitat relative to what
    climate and urbanisation give, as ``scripts/calibrate_grid.py`` writes) and ``smc_coverage`` (the share of
    people that seasonal malaria chemoprevention reaches) are used by the modules. ``bbox`` (west, south, east,
    north) crops the grid. Cells outside the rainfall source's data (for CHIRPS, the sea) are NaN.
    """
    sources = {"rainfall": open_raster(rainfall, rainfall_variable),
               "mean_temperature": open_raster(temperature, temperature_variable)}
    pop = open_raster(population, population_variable)
    if "time" in pop.dims:
        pop = pop.isel(time=-1)
    first = max(s["time"].values[0] for s in sources.values())
    last = min(s["time"].values[-1] for s in sources.values())
    days = slice(np.datetime64(start) if start else first, np.datetime64(end) if end else last)
    sources = {name: da.sel(time=days) for name, da in sources.items()}
    times = sources["rainfall"]["time"].values
    for name, da in sources.items():
        if not np.array_equal(da["time"].values, times):
            raise ValueError(f"{name} does not have the same days as rainfall between {days.start} and {days.stop}")
    if len(times) == 0:
        raise ValueError("no days in common between the climate sources in the requested range")
    expected = np.arange(times[0], times[-1] + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
    if len(times) != len(expected):
        raise ValueError(f"the climate sources skip {len(expected) - len(times)} days; daily data must be complete")

    target_name = {"rainfall": "rainfall", "temperature": "mean_temperature"}[grid]
    target = sources[target_name]
    if bbox is not None:
        west, south, east, north = bbox
        target = target.sel(x=slice(west, east), y=slice(north, south))
    y, x = target["y"].values, target["x"].values
    dy, dx = resolution(target)

    data = {}
    for name, da in sources.items():
        values = target.values if name == target_name else regrid(da.load(), y, x, "mean")
        # A copy: the sea is masked into it below, and asarray would otherwise write into the source's own buffer.
        data[name] = (("time", "y", "x"), np.array(values, dtype=np.float32))
    # Rainfall is on the grid or averaged to it, so it keeps its missing cells; temperature takes the same ones.
    outside = np.isnan(data["rainfall"][1]).all(axis=0)
    data["mean_temperature"][1][:, outside] = np.nan
    pop = pop.load()
    data["population"] = (("y", "x"), regrid(pop, y, x, "sum").astype(np.float32))
    # Share of each cell's people in urban centres and in other urban clusters (GHSL rules on the population grid).
    classes = degree_of_urbanisation(pop)
    total = np.maximum(data["population"][1], 1e-9)
    for name, label in (("urban_share", URBAN_CENTRE), ("periurban_share", URBAN_CLUSTER)):
        people = regrid(pop.where(classes == label, 0.0), y, x, "sum")
        data[name] = (("y", "x"), np.where(data["population"][1] > 0, people / total, 0.0).astype(np.float32))
    for name, path in (static or {}).items():
        values = regrid(open_raster(path).load(), y, x, "mean")
        data[name] = (("y", "x"), np.where(np.isfinite(values), values, STATIC_FILL.get(name, 0.0)).astype(np.float32))
    return xr.Dataset(data, coords={"time": times, "y": y, "x": x},
                      attrs={"cell_km": cell_km(y, dy, dx), "grid": grid,
                             "sources": f"rainfall={rainfall}; temperature={temperature}; population={population}"})
