import numpy as np
import pytest

from malaria_sim import default_priors
from malaria_sim.calibration import abc_smc, as_overrides, distances, from_unit, weighted_quantile, with_values


def test_ranges_map_the_unit_cube_on_their_scale():
    ranges = {"outage_rate": {"low": 0.001, "high": 0.1, "scale": "log"}, "completeness": {"low": 0.5, "high": 0.9, "scale": "logit"},
              "outage_max_months": {"low": 2, "high": 24}}
    low, middle, high = (from_unit(np.full(3, u), ranges) for u in (0.0, 0.5, 1.0))
    assert low["outage_rate"] == pytest.approx(0.001) and high["outage_rate"] == pytest.approx(0.1)
    assert middle["outage_rate"] == pytest.approx(0.01)
    assert 0.5 < middle["completeness"] < 0.9
    assert middle["outage_max_months"] == 13.0  # whole months


def test_values_set_the_value_or_the_spread_between_facilities():
    priors = with_values(default_priors(), {"completeness": 0.7, "completeness.sd": 0.1, "closure_rate": 0.01})
    assert priors["reporting"]["completeness"] == {"value": 0.7, "facility": {"sd": 0.1, "scale": "logit"}}
    assert priors["reporting"]["closure_rate"] == 0.01
    assert as_overrides(default_priors(), {"closure_rate": 0.01}) == {"reporting": {"closure_rate": 0.01}}
    with pytest.raises(ValueError, match="does not vary"):
        with_values(default_priors(), {"closure_rate.sd": 0.1})
    with pytest.raises(ValueError, match="unknown parameter"):
        with_values(default_priors(), {"no_such": 1.0})


def test_distance_skips_statistics_the_observed_data_lacks():
    observed, scale = np.array([1.0, np.nan]), np.ones(2)
    assert distances(np.array([[1.0, 5.0], [np.nan, 5.0]]), observed, scale) == pytest.approx([0.0, 10.0])


def test_abc_recovers_the_parameters_of_a_toy_simulator():
    truth = np.array([0.3, 0.7])

    def simulate(points, first_seed):
        rng = np.random.default_rng(first_seed)
        return np.column_stack([points[:, 0] + points[:, 1], points[:, 0] - points[:, 1]]) + 0.01 * rng.normal(size=points.shape)

    observed = np.array([truth.sum(), truth[0] - truth[1]])
    result = abc_smc(simulate, observed, 2, n_particles=400, n_rounds=5)
    medians = [weighted_quantile(result["points"][:, i], result["weights"], 0.5) for i in range(2)]
    np.testing.assert_allclose(medians, truth, atol=0.03)
    assert result["points"].std(axis=0).max() < 0.05  # far narrower than the unit cube
