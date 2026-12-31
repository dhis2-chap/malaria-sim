"""Malaria on a daily grid: transmission simulated in every populated cell of a raster, one step a day.

Each populated grid cell is a location of the usual simulator, with its own population and its own daily
rainfall and temperature (``malaria_sim.rasters.load`` puts the sources on one grid). ``GRID_PIPELINE`` runs
``climate``, ``interventions`` and ``dynamics`` on the cells with ``default_priors()`` (the facility defaults,
with the variation between cells made spatially smooth by ``grid_priors.yaml``), or any others: a
parameter that varies between locations varies between cells, and its spatially smooth part is drawn on the
grid by FFT (``space.Grid``), so a country of ten thousand cells needs no distance matrix. Travel between cells
(``dynamics.mobility``) is computed on the grid in the same way.

There is no reporting: the outputs are the true daily state of each cell, as (time, y, x) rasters:

- ``prevalence``: share of people infected (clinical, treated or asymptomatic) at the end of the day. This is
  all ages and every infection the model carries, so it is not directly the PfPR(2-10) of survey maps such as
  the Malaria Atlas Project: those count children 2-10 by microscopy or RDT and need standardising between age
  ranges (Smith et al. 2007, Malar J 6:131). Expect the model's number to be the lower of the two;
- ``prevalence_microscopy``, ``prevalence_rdt``: the share a blood slide or a rapid test would find positive
  (all ages; see ``modules.dynamics``), and ``prevalence_microscopy_u5``, ``prevalence_rdt_u5``: the same in
  children under five, which is what household surveys measure;
- ``incidence``: clinical cases treated that day (people), ``clinical_incidence``: all clinical cases;
- ``eir``: infectious bites per person that day;
- ``human_biting_rate``: bites per person that day by any adult female mosquito, and ``sporozoite_rate``: the
  share of them that are infectious (what landing catches and dissections measure);

and, with ``variables="all"``, every climate and intervention array too. Cells without people, or outside the
climate data, are NaN. Rates are per person, so ``larval_capacity`` (mosquitoes per person) sets transmission
intensity whatever a cell's density.

    from malaria_sim import config, grid, rasters
    covariates = rasters.load(rainfall=..., temperature=..., population=..., start="2022-01-01")
    seed, priors = config.load({"seed": 1}, base=grid.default_priors())
    simulated, checkpoint = grid.run(covariates, priors, seed)
    simulated.to_netcdf("prevalence.nc")

A checkpoint continues the same world on later days, as ``malaria_sim.model.run``: pass it with covariates that
start the day after the last simulated one (on the same cells) and a different seed.
"""

from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from .config import default_priors as facility_priors
from .config import merge_priors
from .context import Context
from .model import run as run_model
from .modules import climate, dynamics, interventions
from .space import Grid

GRID_PIPELINE = (climate, interventions, dynamics)
OUTPUTS = ("prevalence", "incidence", "clinical_incidence", "eir", "prevalence_microscopy", "prevalence_rdt",
           "prevalence_microscopy_u5", "prevalence_rdt_u5", "incidence_u5", "prevalence_microscopy_adult",
           "prevalence_microscopy_school", "human_biting_rate", "sporozoite_rate")
# Optional covariates constant in time.
STATIC = ("urban_share", "periurban_share", "built_share", "water_share", "lift_m", "relief_m", "valley_share",
          "improved_housing", "travel_minutes", "habitat_multiplier", "smc_coverage", "itn_coverage",
          "irs_coverage") + dynamics.HABITAT_COVARIATES
GRID_PRIORS = Path(__file__).parent / "grid_priors.yaml"


def default_priors() -> dict:
    """The facility defaults with ``grid_priors.yaml`` on top: variation between cells is spatially smooth."""
    return merge_priors(facility_priors(), yaml.safe_load(GRID_PRIORS.read_text()))


def cells(covariates: xr.Dataset, min_population: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the cells to simulate: at least ``min_population`` people and climate every day."""
    climate_ok = (covariates["rainfall"].notnull().all("time") & covariates["mean_temperature"].notnull().all("time"))
    return np.nonzero((covariates["population"] >= min_population).values & climate_ok.values)


def context(covariates: xr.Dataset, period_offset: int = 0, min_population: float = 1.0) -> Context:
    """The cells of ``covariates`` (from ``rasters.load``) by days, placed on their grid."""
    rows, cols = cells(covariates, min_population)
    if len(rows) == 0:
        raise ValueError("no cell has both people and complete climate data")
    times = pd.DatetimeIndex(covariates["time"].values)
    n_days = len(times)
    data = {name: covariates[name].values[:, rows, cols].T.astype(float)
            for name in ("rainfall", "mean_temperature", "relative_humidity", "temperature_range") if name in covariates}  # the last two may be absent
    for name in ("population",) + STATIC:
        if name in covariates:  # constant in time: a broadcast view, not a copy
            data[name] = np.broadcast_to(covariates[name].values[rows, cols].astype(float)[:, None], (len(rows), n_days))
    y, x = covariates["y"].values, covariates["x"].values
    return Context(
        locations=[f"{r}_{c}" for r, c in zip(rows, cols)],
        coords=np.c_[y[rows], x[cols]],
        periods=[d.strftime("%Y-%m-%d") for d in times],
        data=data,
        period_offset=period_offset,
        grid=Grid(np.c_[rows, cols], (len(y), len(x)), tuple(covariates.attrs["cell_km"])),
    )


def to_rasters(ctx: Context, arrays: dict, covariates: xr.Dataset, variables=OUTPUTS) -> xr.Dataset:
    """Arrays of cells by days back to (time, y, x) rasters, NaN outside the simulated cells."""
    rows, cols = ctx.grid.square[:, 0], ctx.grid.square[:, 1]
    names = list(arrays) if variables == "all" else list(variables)
    shape = (ctx.n_periods, *ctx.grid.shape)
    data = {}
    for name in names:
        raster = np.full(shape, np.nan, dtype=np.float32)
        raster[:, rows, cols] = np.broadcast_to(arrays[name], (ctx.n_facilities, ctx.n_periods)).T
        data[name] = (("time", "y", "x"), raster)
    simulated = np.zeros(ctx.grid.shape, dtype=bool)
    simulated[rows, cols] = True
    for name in ("population",) + STATIC:
        if name in covariates:
            data[name] = (("y", "x"), np.where(simulated, covariates[name].values, np.nan))
    return xr.Dataset(data, coords={"time": covariates["time"], "y": covariates["y"], "x": covariates["x"]},
                      attrs={"cell_km": covariates.attrs["cell_km"]})


def run(covariates: xr.Dataset, priors: dict, seed: int, checkpoint: dict | None = None,
        pipeline: tuple[ModuleType, ...] = GRID_PIPELINE, variables=OUTPUTS,
        min_population: float = 1.0) -> tuple[xr.Dataset, dict]:
    """Simulate every populated cell of ``covariates``; returns the rasters (see the module docstring) and a
    checkpoint to continue from."""
    offset = checkpoint["next_offset"] if checkpoint else 0
    if checkpoint and not str(covariates["time"].values[0])[:10] > checkpoint["last_period"]:
        raise ValueError(f"a continued simulation must start after the checkpoint's last day, {checkpoint['last_period']}")
    ctx = context(covariates, offset, min_population)
    arrays, new_checkpoint = run_model(ctx, priors, seed, checkpoint, pipeline)
    return to_rasters(ctx, arrays, covariates, variables), new_checkpoint


def population_weighted(simulated: xr.Dataset, name: str = "prevalence") -> xr.DataArray:
    """Daily mean of a per-person output over all cells, weighted by their population."""
    weight = simulated["population"].fillna(0)
    return (simulated[name] * weight).sum(("y", "x")) / weight.where(simulated[name].notnull()).sum(("y", "x"))
