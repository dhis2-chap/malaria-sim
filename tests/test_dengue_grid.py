from datetime import date, timedelta

import numpy as np
import pytest

from malaria_sim import Context, dengue
from malaria_sim.dengue import grid


def contexts(n_cells=6, years=2):
    days = [date(2001, 1, 1) + timedelta(i) for i in range(365 * years)]
    t = np.arange(len(days))
    temperature = 27 + 3 * np.sin(2 * np.pi * t / 365.25) + np.zeros((n_cells, 1))
    rain = np.maximum(0, 6 * np.sin(2 * np.pi * (t - 90) / 365.25) + 2) + np.zeros((n_cells, 1))
    cells = Context([f"c{i}" for i in range(n_cells)], np.c_[15 + 0.2 * np.arange(n_cells), np.full(n_cells, 100.0)],
                    [d.isoformat() for d in days],
                    {"rainfall": rain, "mean_temperature": temperature, "population": np.full((n_cells, len(days)), 5e4)})
    months = sorted({d.strftime("%Y-%m") for d in days})
    units = Context(["a", "b"], np.array([[15.2, 100.0], [15.8, 100.0]]), months,
                    {"rainfall": np.zeros((2, len(months))), "mean_temperature": np.zeros((2, len(months))),
                     "population": np.full((2, len(months)), 1.5e5)})
    return cells, units, np.repeat([0, 1], n_cells // 2)


def test_daily_context():
    cells, units, _ = contexts()
    assert cells.per_year == 365.25 and cells.steps_per_period == 1 and (cells.days == 1).all()
    period = grid.period_of_day(cells, units)
    assert period[0] == 0 and period[31] == 1 and period[-1] == units.n_periods - 1


def test_grid_run_sums_cells_to_units():
    cells, units, unit_of_cell = contexts()
    priors = dengue.default_priors()
    priors["dynamics"]["burn_in_years"] = 10
    arrays, checkpoint = grid.run(cells, units, unit_of_cell, priors, seed=1)
    assert arrays["cases"].shape == (2, units.n_periods)
    assert arrays["cell_incidence"].shape == (6, cells.n_periods)
    summed = grid.aggregate(arrays["cell_incidence"], unit_of_cell, grid.period_of_day(cells, units), 2,
                            units.n_periods)
    np.testing.assert_allclose(arrays["incidence"], summed, rtol=1e-5)
    assert np.isfinite(arrays["expected_reported"]).all() and arrays["incidence"].sum() > 0
    assert "reporting.confirmation_rate.value" in checkpoint["world"]
    assert set(checkpoint["state"]) == {"climate", "dynamics", "reporting", "noise"}


def test_days_outside_units_rejected():
    cells, units, unit_of_cell = contexts()
    short = Context(units.locations, units.coords, units.periods[:-1],
                    {k: v[:, :-1] for k, v in units.data.items()})
    with pytest.raises(ValueError):
        grid.period_of_day(cells, short)
