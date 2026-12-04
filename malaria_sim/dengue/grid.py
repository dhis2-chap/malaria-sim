"""Dengue on a daily grid, reported by org unit and period.

Transmission runs on **cells**: pieces of a regular grid, each inside one org unit, with their own population
and daily weather (gridded rainfall and temperature, for example from Open Geo Service). Each cell runs the
dengue ``climate`` and ``dynamics`` modules with one step a day and the day's weather, rather than a period's
mean. The symptomatic cases of the cells are then summed to their org unit and to the org unit's periods (months
or weeks), and the malaria simulator's ``reporting`` and ``noise`` modules turn them into reported counts there,
as in the org unit model (``dengue.PIPELINE``).

    from malaria_sim.dengue import grid
    arrays, checkpoint = grid.run(cells, units, unit_of_cell, priors, seed)

``cells`` is a ``Context`` with daily periods (``YYYY-MM-DD``): ``rainfall`` in mm a day, ``mean_temperature`` in
C and ``population``, cells by days. ``units`` is a ``Context`` of the org units by their periods, which must
cover the same days; its ``population`` is used by reporting. ``unit_of_cell`` gives each cell's org unit (an
index into ``units.locations``). The returned arrays are those of the org unit model, units by periods
(``incidence``, ``infections``, ``expected_reported``, ``is_reported``, ``cases``), plus ``cell_incidence``,
cells by days. The checkpoint holds both stages' states, so a run continued from it keeps the same world.
"""

from datetime import date

import jax.numpy as jnp
import numpy as np
from numpyro import handlers

from ..context import Context, period_start
from ..modules import noise, reporting
from ..priors import Params
from . import climate, dynamics

CELL_PIPELINE = (climate, dynamics)
UNIT_PIPELINE = (reporting, noise)
SUMMED = ("incidence", "infections")


def period_of_day(cells: Context, units: Context) -> np.ndarray:
    """Index into ``units.periods`` of each day in ``cells``; every day must fall in one of them."""
    starts = np.array([d.toordinal() for d in units.starts])
    ends = starts + units.days.astype(int)
    days = np.array([period_start(p).toordinal() for p in cells.periods])
    index = np.searchsorted(starts, days, side="right") - 1
    if (index < 0).any() or (days >= ends[np.clip(index, 0, None)]).any():
        first = date.fromordinal(int(days[0]))
        raise ValueError(f"the cells' days (from {first}) are not all inside the org units' periods")
    return index


def aggregate(values, unit_of_cell, period, n_units: int, n_periods: int):
    """Sum cells by days to units by periods."""
    values = jnp.asarray(values)
    by_unit = jnp.zeros((n_units, values.shape[1])).at[jnp.asarray(unit_of_cell)].add(values)
    return jnp.zeros((n_units, n_periods)).at[:, jnp.asarray(period)].add(by_unit)


def _stage(pipeline, ctx, priors, arrays, state, states):
    for module in pipeline:
        with handlers.scope(prefix=module.NAME, divider="."):
            outputs, states[module.NAME] = module.run(
                ctx, Params(module.NAME, priors.get(module.NAME, {}), ctx), arrays, (state or {}).get(module.NAME))
        arrays.update(outputs)
    return arrays


def model(cells: Context, units: Context, unit_of_cell, period, priors: dict, state: dict | None = None):
    states: dict = {}
    cell_arrays = _stage(CELL_PIPELINE, cells, priors, {}, state, states)
    arrays = {name: aggregate(cell_arrays[name], unit_of_cell, period, units.n_facilities, units.n_periods)
              for name in SUMMED}
    arrays = _stage(UNIT_PIPELINE, units, priors, arrays, state, states)
    arrays["cell_incidence"] = cell_arrays["incidence"]
    return arrays, states


def run(cells: Context, units: Context, unit_of_cell, priors: dict, seed: int,
        checkpoint: dict | None = None) -> tuple[dict, dict]:
    """Simulate; returns the arrays (see the module docstring) and a checkpoint, as ``malaria_sim.model.run``."""
    unit_of_cell = np.asarray(unit_of_cell)
    if len(unit_of_cell) != cells.n_facilities:
        raise ValueError("unit_of_cell needs one org unit per cell")
    period = period_of_day(cells, units)
    fn = handlers.seed(model, rng_seed=seed)
    state = None
    if checkpoint:
        if checkpoint["locations"] != cells.locations:
            raise ValueError("the checkpoint is for a different set of cells")
        fn = handlers.substitute(fn, data=checkpoint["world"])
        state = checkpoint["state"]
    with handlers.trace() as trace:
        arrays, states = fn(cells, units, unit_of_cell, period, priors, state)
    world = {name: site["value"] for name, site in trace.items()
             if site["type"] == "sample" and (site.get("infer") or {}).get("world")}
    if checkpoint:
        world = {**checkpoint["world"], **world}
    new_checkpoint = {"locations": cells.locations, "last_period": cells.periods[-1],
                      "next_offset": cells.period_offset + cells.n_periods, "world": world, "state": states}
    return {name: np.asarray(value) for name, value in arrays.items()}, new_checkpoint
