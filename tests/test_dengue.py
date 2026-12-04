"""Tests of the dengue simulator (malaria_sim.dengue)."""

import numpy as np
import pytest

from malaria_sim import Context, dengue
from malaria_sim.dengue import dynamics
from malaria_sim.model import run


def _context(n=3, years=3, start_year=2000, temperature=27.0):
    months = np.arange(12 * years) % 12
    temp = temperature + 2.5 * np.sin(2 * np.pi * (months - 2) / 12)
    rain = 150 + 140 * np.sin(2 * np.pi * (months - 5) / 12)
    periods = [f"{start_year + m // 12}-{m % 12 + 1:02d}" for m in range(12 * years)]
    return Context([f"l{i}" for i in range(n)], np.column_stack([15 + np.arange(n) * 0.3, 100.0 + np.zeros(n)]),
                   periods, {"rainfall": np.tile(rain, (n, 1)), "mean_temperature": np.tile(temp, (n, 1)),
                             "population": np.full((n, 12 * years), 200000.0)})


@pytest.fixture(scope="module")
def priors():
    p = dengue.default_priors()
    p["dynamics"]["burn_in_years"] = 10
    return p


def test_runs_and_outputs_are_finite(priors):
    arrays, checkpoint = run(_context(), priors, 0, pipeline=dengue.PIPELINE)
    for name in ("cases", "incidence", "infections", "naive_share"):
        assert arrays[name].shape == (3, 36)
    assert np.isfinite(arrays["incidence"]).all() and (arrays["incidence"] >= 0).all()
    assert (arrays["incidence"] <= arrays["infections"] + 1e-6).all()


def test_people_are_conserved(priors):
    _, checkpoint = run(_context(), priors, 0, pipeline=dengue.PIPELINE)
    s = checkpoint["state"]["dynamics"]
    total = np.asarray(s["S0"] + s["R"]) + sum(np.asarray(s[k]).sum(1) for k in ("E1", "I1", "C", "S1", "E2", "I2"))
    assert np.allclose(total, 1.0, atol=1e-4)


def test_cold_climate_has_less_transmission(priors):
    warm, _ = run(_context(temperature=28.0), priors, 0, pipeline=dengue.PIPELINE)
    cold, _ = run(_context(temperature=16.0), priors, 0, pipeline=dengue.PIPELINE)
    assert cold["infections"].sum() < 0.2 * warm["infections"].sum()


def test_continues_from_checkpoint(priors):
    _, checkpoint = run(_context(years=2), priors, 0, pipeline=dengue.PIPELINE)
    later, _ = run(_context(years=1, start_year=2002), priors, 1, checkpoint, pipeline=dengue.PIPELINE)
    assert np.isfinite(later["incidence"]).all()


def test_serotype_compartments():
    assert set(dynamics.COMPARTMENTS) >= {"S0", "S1", "C", "R", "Iv"}
