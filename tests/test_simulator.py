import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import yaml
from numpyro import handlers

from malaria_sim import Context, default_priors, load, load_checkpoint, period_start, save_checkpoint, simulate_dataset
from malaria_sim.config import apply_options
from malaria_sim.modules import DEFAULT_PIPELINE, LATENT_PIPELINE, dynamics
from malaria_sim.priors import Params, sample_spec
from malaria_sim.space import facility_coordinates

ROOT = Path(__file__).parents[1]
# Facility constants without variation between facilities, so mechanism tests compare like with like.
FLAT = {
    "larval_capacity": {"value": 0.15, "facility": {"sd": 0.0, "scale": "log"}},
    "treatment_seeking": {"value": 0.6, "facility": {"sd": 0.0, "scale": "logit"}},
    "imported_per_1000_per_year": {"value": 2.0, "facility": {"sd": 0.0, "scale": "log"}},
    "habitat_noise_sd": 0.0,
}


def make_covariates(tmp_path, n_facilities=4, n_years=3, period="month"):
    prefix = tmp_path / f"cov_{n_facilities}_{n_years}_{period}"
    subprocess.run(
        [sys.executable, ROOT / "scripts" / "make_covariates.py", prefix, "--n-facilities", str(n_facilities),
         "--n-years", str(n_years), "--period", period],
        check=True, capture_output=True,
    )
    return pd.read_csv(prefix.with_suffix(".csv")), facility_coordinates(str(prefix.with_suffix(".geojson"))), prefix


@pytest.fixture(scope="module")
def monthly(tmp_path_factory):
    return make_covariates(tmp_path_factory.mktemp("monthly"))


def simulate_with(df, coords, options, seed=1, **kwargs):
    _, priors = load({**FLAT, **options})
    return simulate_dataset(df, coords, priors, seed, truth=True, **kwargs)


def per_person_year(out, column="true_incidence"):
    years = out["time_period"].nunique() / 12
    return (out[column].sum() / out.groupby("location")["population"].mean().sum()) / years


# Structure


def test_parameter_names_are_unique_across_modules():
    names = [name for params in default_priors().values() for name in params]
    assert len(names) == len(set(names))


def test_every_module_has_a_prior_file():
    assert {module.NAME for module in DEFAULT_PIPELINE + LATENT_PIPELINE} == set(default_priors())


@pytest.mark.parametrize("period", ["month", "week"])
def test_simulates_monthly_and_weekly_data(tmp_path, period):
    df, coords, _ = make_covariates(tmp_path, n_facilities=3, n_years=2, period=period)
    out, _ = simulate_with(df, coords, {})
    assert len(out) == len(df)
    cases = out["disease_cases"]
    assert 0 < cases.isna().sum() < len(out) and (cases.dropna() >= 0).all()
    assert not out.filter(like="true_").isna().any().any()
    assert out["true_incidence"].sum() > 0


def test_keeps_observed_values_and_saves_a_checkpoint(tmp_path, monthly):
    df, coords, _ = monthly
    df = df.copy()
    df["disease_cases"] = np.nan
    df.loc[df.index[0], "disease_cases"] = 12345.0
    seed, priors = load({"seed": 3})
    out, checkpoint = simulate_dataset(df, coords, priors, seed)
    assert 12345.0 in out["disease_cases"].to_numpy()
    save_checkpoint(checkpoint, tmp_path / "cp.npz")
    assert load_checkpoint(tmp_path / "cp.npz")["next_offset"] == df["time_period"].nunique()


def test_unknown_option_fails():
    with pytest.raises(ValueError, match="unknown simulation options"):
        load({"larval_capacty": 0.2})


# Continuing a simulation


def test_continuing_from_a_checkpoint_matches_one_run(tmp_path, monthly):
    """With the per-period habitat noise off, transmission is deterministic given the world, so a run continued
    from a checkpoint must reproduce the same incidence as one run over all periods. Stockouts are off too: they
    are per-period randomness, drawn afresh with the continued run's seed."""
    df, coords, _ = monthly
    options = {"stockout_rate": 0.0}
    full, _ = simulate_with(df, coords, options)
    first = df[df["time_period"] < "2017"]
    rest = df[df["time_period"] >= "2017"]
    _, checkpoint = simulate_with(first, coords, options)
    save_checkpoint(checkpoint, tmp_path / "cp.npz")
    continued, _ = simulate_with(rest, coords, options, seed=99, checkpoint=load_checkpoint(tmp_path / "cp.npz"))
    expected = full[full["time_period"] >= "2017"].reset_index(drop=True)
    np.testing.assert_allclose(continued["true_incidence"], expected["true_incidence"], rtol=1e-4)
    np.testing.assert_allclose(continued["true_expected_reported"] / continued["true_incidence"],
                               expected["true_expected_reported"] / expected["true_incidence"], rtol=1e-4,
                               err_msg="facility-level reporting parameters must stay the same")


def test_continuing_must_start_after_the_checkpoint(monthly):
    df, coords, _ = monthly
    _, checkpoint = simulate_with(df, coords, {})
    with pytest.raises(ValueError, match="must start after"):
        simulate_with(df, coords, {}, checkpoint=checkpoint)


# Mechanism


def test_no_local_transmission_when_too_cold(monthly):
    df, coords, _ = monthly
    warm, _ = simulate_with(df, coords, {})
    cold, _ = simulate_with(df.assign(mean_temperature=14.0), coords, {})
    assert warm["true_eir"].sum() > 1
    assert cold["true_eir"].sum() < 1e-3
    # Only imported infections are left: about 2 per 1000 a year, of which a share is clinical and treated.
    assert per_person_year(cold) < 0.003 < per_person_year(warm)


def test_clinical_incidence_saturates_with_transmission(monthly):
    """Clinical immunity: 20 times the mosquitoes gives many more infectious bites but not many more cases."""
    df, coords, _ = monthly
    base, _ = simulate_with(df, coords, {})
    intense, _ = simulate_with(df, coords, {"larval_capacity": 3.0})
    assert intense["true_eir"].sum() > 10 * base["true_eir"].sum()
    assert per_person_year(intense, "true_clinical_incidence") < 1.5 * per_person_year(base, "true_clinical_incidence")
    assert intense["true_prevalence"].mean() > base["true_prevalence"].mean()


def test_bed_nets_reduce_cases_after_the_campaign(monthly):
    df, coords, _ = monthly
    without, _ = simulate_with(df, coords, {})
    nets, _ = simulate_with(df, coords, {"itn_first_year": 2016, "itn_coverage": {"value": 0.7, "facility": {"sd": 0.0}}})
    before, after = without["time_period"] < "2016", without["time_period"] >= "2016-06"
    np.testing.assert_allclose(nets.loc[before, "true_incidence"], without.loc[before, "true_incidence"], rtol=1e-5)
    assert nets.loc[after, "true_incidence"].sum() < 0.7 * without.loc[after, "true_incidence"].sum()


def test_spraying_suppresses_cases_and_they_return_when_it_stops(tmp_path):
    df, coords, _ = make_covariates(tmp_path, n_facilities=3, n_years=6)
    without, _ = simulate_with(df, coords, {})
    irs = {"irs_start_year": 2016, "irs_stop_year": 2017, "irs_sprayed_fraction": 1.0}
    sprayed, _ = simulate_with(df, coords, irs)
    period = without["time_period"]
    before, during, late = period < "2016", period.between("2016-06", "2017-12"), period >= "2019-06"
    np.testing.assert_allclose(sprayed.loc[before, "true_incidence"], without.loc[before, "true_incidence"], rtol=1e-5)
    assert sprayed.loc[during, "true_incidence"].sum() < 0.5 * without.loc[during, "true_incidence"].sum()
    assert sprayed.loc[during, "true_irs_effect"].gt(0).all() and sprayed.loc[late, "true_irs_effect"].eq(0).all()
    assert sprayed.loc[late, "true_incidence"].sum() > 0.7 * without.loc[late, "true_incidence"].sum()


def test_shared_habitat_noise_moves_facilities_together(monthly):
    df, coords, _ = monthly
    noisy = {"habitat_noise_sd": 1.0, "habitat_noise_ar": 0.9}

    def incidence(options):
        out, _ = simulate_with(df, coords, options)
        return np.log(out.pivot(index="time_period", columns="location", values="true_incidence"))

    calm = incidence({**noisy, "habitat_noise_sd": 0.0})

    def mean_correlation(shared):
        # The noise's own effect: log incidence relative to the same world without habitat noise.
        corr = (incidence({**noisy, "habitat_noise_shared": shared}) - calm).corr().to_numpy()
        return corr[np.triu_indices_from(corr, 1)].mean()

    assert mean_correlation(1.0) > mean_correlation(0.0) + 0.3


def test_habitat_trend_lowers_cases_over_the_years(monthly):
    df, coords, _ = monthly
    flat, _ = simulate_with(df, coords, {})
    falling, _ = simulate_with(df, coords, {"habitat_trend": -0.5})
    periods = sorted(flat["time_period"].unique())
    first, last = flat["time_period"].isin(periods[:6]), flat["time_period"].isin(periods[-12:])

    def share(mask):
        return falling.loc[mask, "true_incidence"].sum() / flat.loc[mask, "true_incidence"].sum()

    assert share(first) > 0.8
    assert share(last) < 0.7


def test_recording_drift_shifts_and_disruptions_change_only_what_is_recorded(monthly):
    df, coords, _ = monthly
    base, _ = simulate_with(df, coords, {"stockout_rate": 0.0})
    options = {"stockout_rate": 0.0, "recording_noise_sd": 0.3, "level_shift_rate": 0.1,
               "disruption_rate": 0.2, "disruption_factor": 0.5}
    changed, _ = simulate_with(df, coords, options)
    np.testing.assert_allclose(changed["true_incidence"], base["true_incidence"], rtol=1e-5)
    ratio = changed["true_expected_reported"] / base["true_expected_reported"]
    assert ratio.std() > 0.1
    # Disruptions hit every facility in the same months.
    by_month = ratio.groupby(changed["time_period"]).min()
    assert (by_month < 0.6).any()


def test_mobility_evens_out_incidence_between_facilities(monthly):
    df, coords, _ = monthly
    # Low and uneven transmission, where incidence follows the force of infection (it saturates when high).
    varied = {"larval_capacity": {"value": 0.05, "facility": {"sd": 1.5, "scale": "log"}}}

    def spread(options):
        out, _ = simulate_with(df, coords, {**varied, **options})
        per_person = (out["true_incidence"] / out["population"]).groupby(out["location"]).mean()
        return np.log(per_person).std()

    assert spread({"mobility": 0.8, "mobility_range_km": 1000.0}) < 0.8 * spread({})


def test_new_parameters_can_be_drawn_from_distributions(monthly):
    # Parameters are sampled on first use; one used only inside a scan must still be sampled outside it.
    df, coords, _ = monthly
    drawn = {name: {"dist": "uniform", "low": 0.05, "high": 0.2} for name in (
        "recording_noise_sd", "level_shift_rate", "disruption_rate", "flushing", "mobility", "habitat_noise_shared")}
    out, _ = simulate_with(df, coords, {**drawn, "habitat_trend": {"dist": "normal", "loc": 0.0, "scale": 0.1}})
    assert out["true_incidence"].notna().all()


def test_chemoprevention_reduces_cases_in_its_window(monthly):
    df, coords, _ = monthly
    without, _ = simulate_with(df, coords, {})
    smc, _ = simulate_with(df, coords, {"smc_start_year": 2016, "smc_first_month": 11, "smc_last_month": 2, "smc_effect": 0.8})
    months = np.array([period_start(p).month for p in without["time_period"]])
    window = np.isin(months, [12, 1, 2, 3]) & (without["time_period"] >= "2016").to_numpy()
    assert smc.loc[window, "true_incidence"].sum() < 0.6 * without.loc[window, "true_incidence"].sum()


def test_rainy_season_drives_the_case_season(monthly):
    df, coords, _ = monthly
    out, _ = simulate_with(df, coords, {})
    months = np.array([period_start(p).month for p in out["time_period"]])
    rain = out.groupby(months)["rainfall"].mean()
    cases = out.groupby(months)["true_incidence"].mean()
    assert cases.max() / cases.min() > 2
    # Cases peak after the rains: the peak month of cases is 1-3 months after the peak month of rain.
    assert (cases.idxmax() - rain.idxmax()) % 12 in (1, 2, 3)


# Modularity


def test_changing_observation_noise_leaves_transmission_unchanged(monthly):
    df, coords, _ = monthly
    base, _ = simulate_with(df, coords, {})
    noisier, _ = simulate_with(df, coords, {"dispersion": 0.5, "outlier_rate": 0.2})
    np.testing.assert_allclose(base["true_incidence"], noisier["true_incidence"])
    assert not base["disease_cases"].equals(noisier["disease_cases"])


def test_a_module_can_be_swapped(monthly):
    df, coords, _ = monthly

    class ConstantDynamics:
        NAME, INPUTS, OUTPUTS = "dynamics", dynamics.INPUTS, dynamics.OUTPUTS

        @staticmethod
        def run(ctx, p, inputs, state):
            shape = (ctx.n_facilities, ctx.n_periods)
            ones = jnp.ones(shape)
            return {"incidence": 1000 * ones, "clinical_incidence": ones, "prevalence": ones, "eir": ones}, {}

    pipeline = tuple(ConstantDynamics if m is dynamics else m for m in DEFAULT_PIPELINE)
    out, _ = simulate_with(df, coords, {"stockout_rate": 0.0, "outlier_rate": 0.0, "dispersion": 1e6,
                                        "confirmation_rate": {"value": 1.0 - 1e-9, "facility": {"sd": 0.0}},
                                        "reporting_trend": 0.0}, pipeline=pipeline)
    assert out["disease_cases"].dropna().between(850, 1150).all()


# Priors


def test_specs_sample_and_fail_clearly():
    with handlers.seed(rng_seed=0):
        assert sample_spec(5.0, "p") == 5.0
        assert 9 < sample_spec({"dist": "normal", "loc": {"dist": "uniform", "low": 10, "high": 11}, "scale": 0.01}, "q") < 11.1
        assert sample_spec({"dist": "choice", "values": [3, 4]}, "r") in (3, 4)
        with pytest.raises(ValueError, match="unknown distribution"):
            sample_spec({"dist": "nromal", "loc": 0, "scale": 1}, "s")
        with pytest.raises(ValueError, match="normal takes loc, scale"):
            sample_spec({"dist": "normal", "mean": 0, "scale": 1}, "t")


def test_plain_option_keeps_facility_variation_and_dict_replaces():
    priors = apply_options(default_priors(), {"larval_capacity": 0.3, "dispersion": {"dist": "uniform", "low": 1, "high": 2}})
    assert priors["dynamics"]["larval_capacity"]["value"] == 0.3
    assert priors["dynamics"]["larval_capacity"]["facility"]["sd"] == 0.8
    assert priors["noise"]["dispersion"]["dist"] == "uniform"


def test_spatial_variation_is_smooth():
    rng = np.random.default_rng(0)
    near = np.array([[10.0, 10.0], [10.001, 10.0]])
    far = rng.uniform(0, 20, (60, 2))
    coords = np.vstack([near, far])
    ctx = Context([f"f{i}" for i in range(len(coords))], coords, ["2020-01"], {})
    spec = {"value": 1.0, "facility": {"sd": 1.0, "scale": "log", "spatial_fraction": 1.0, "range_km": 50.0}}
    spreads, gaps = [], []
    for seed in range(8):
        with handlers.seed(rng_seed=seed):
            values = np.log(np.asarray(Params("m", {"p": spec}, ctx)("p"))[:, 0])
        gaps.append(abs(values[0] - values[1]))
        spreads.append(values[2:].std())
    assert max(gaps) < 0.05  # the kernel nugget (1e-4) adds a little independent variation
    assert 0.7 < np.mean(spreads) < 1.3


def test_worlds_command_draws_different_worlds(tmp_path, monthly):
    df, _, prefix = monthly
    csv = tmp_path / "cov.csv"
    df.to_csv(csv, index=False)
    out_dir = tmp_path / "worlds"
    subprocess.run(
        [sys.executable, "-m", "malaria_sim", "worlds", csv, prefix.with_suffix(".geojson"), out_dir, "--n-worlds", "2",
         "--priors", ROOT / "examples" / "broad_priors.yaml"],
        check=True, capture_output=True, cwd=ROOT,
    )
    worlds = [yaml.safe_load((out_dir / f"world_{seed}.yaml").read_text()) for seed in range(2)]
    assert worlds[0]["noise.dispersion"] != worlds[1]["noise.dispersion"]
    data = pd.read_csv(out_dir / "world_0.csv")
    assert {"true_incidence", "true_eir", "true_prevalence", "disease_cases"} <= set(data.columns)
    assert (out_dir / "world_1.npz").exists()
