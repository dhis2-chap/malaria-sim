import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from malaria_sim import load, simulate_dataset
from malaria_sim.modules import LATENT_PIPELINE
from malaria_sim.summary import parent_shape, summarise

ROOT = Path(__file__).parents[1]
# No reporting problems at all, so each test switches on the one it is about.
CLEAN = {
    "baseline_cases": {"value": 2000.0, "facility": {"sd": 0.5, "scale": "log"}},
    "completeness": {"value": 1.0 - 1e-9, "facility": {"sd": 0.0, "scale": "logit"}},
    "confirmation_rate": {"value": 0.85, "facility": {"sd": 0.0, "scale": "logit"}},
    "outage_rate": 0.0, "stockout_rate": 0.0, "late_start_fraction": 0.0, "outlier_rate": 0.0, "reporting_trend": 0.0,
}


def make_frame(n_parents=6, per_parent=10, n_weeks=104):
    weeks = [date(2022, 1, 3) + timedelta(weeks=i) for i in range(n_weeks)]
    periods = [f"{d.isocalendar().year}-W{d.isocalendar().week:02d}" for d in weeks]
    locations = [str(i) for i in range(n_parents * per_parent)]
    parents = {loc: f"p{int(loc) // per_parent}" for loc in locations}
    return pd.DataFrame([(loc, period) for loc in locations for period in periods], columns=["location", "time_period"]), parents


def simulate(options, seed=1, frame=None, **kwargs):
    df, parents = make_frame()
    _, priors = load({**CLEAN, **options})
    out, checkpoint = simulate_dataset(df if frame is None else frame, None, priors, seed, truth=True,
                                       pipeline=LATENT_PIPELINE, parents=parents, **kwargs)
    return out, parents, checkpoint


def test_facilities_of_a_parent_share_the_curve():
    out, parents, _ = simulate({})
    wide = out.pivot(index="location", columns="time_period", values="true_incidence")
    relative = wide.div(wide.mean(axis=1), axis=0)
    parent = pd.Series(parents)[relative.index]
    within = relative.groupby(parent.to_numpy()).std().to_numpy().max()
    between = relative.groupby(parent.to_numpy()).mean().std().to_numpy().mean()
    assert within < 1e-4 < between
    assert 1000 < wide.sum(axis=1).median() / 2 < 4000  # baseline_cases a year


def test_latent_simulation_continues_from_a_checkpoint():
    df, _ = make_frame()
    periods = sorted(df["time_period"].unique())
    first, second = df[df["time_period"] < periods[52]], df[df["time_period"] >= periods[52]]
    a, _, checkpoint = simulate({}, frame=first)
    b, _, _ = simulate({}, seed=2, frame=second, checkpoint=checkpoint)
    level = lambda out: out.groupby("location")["true_incidence"].mean()
    assert np.corrcoef(np.log(level(a)), np.log(level(b)))[0, 1] > 0.9  # the same facilities stay large


def test_observed_shape_replaces_the_curve():
    observed, parents, _ = simulate({})
    frame = parent_shape(observed[["location", "time_period", "disease_cases"]], parents).drop(columns="disease_cases")
    out, _, _ = simulate({}, seed=5, frame=frame)

    def curves(d, column):  # each parent's total over time, relative to its mean (the worlds differ in level)
        wide = d.assign(parent=d["location"].map(parents)).pivot_table(index="parent", columns="time_period", values=column, aggfunc="sum")
        return np.log(wide.div(wide.mean(axis=1), axis=0) + 0.01).to_numpy().ravel()

    assert np.corrcoef(curves(observed, "disease_cases"), curves(out, "true_incidence"))[0, 1] > 0.95


def test_summary_statistics_respond_to_their_reporting_mechanism():
    clean = summarise(*simulate({})[:2])
    assert clean["gaps_per_facility_year"] < 0.02 and clean["late_start_fraction"] == 0

    outages = summarise(*simulate({"outage_rate": 0.05, "outage_max_months": 6})[:2])
    assert outages["gaps_per_facility_year"] > 0.2 and outages["gap_months_q50"] > 1

    misses = summarise(*simulate({"completeness": {"value": 0.8, "facility": {"sd": 0.0, "scale": "logit"}}})[:2])
    assert 0.15 < misses["zero_expected_30_up"] < 0.25 and misses["gap_short_fraction"] > 0.9

    late = summarise(*simulate({"late_start_fraction": 0.5, "late_start_max_months": 12})[:2])
    assert late["late_start_fraction"] > 0.3

    closures = summarise(*simulate({"closure_rate": 0.02})[:2])
    assert closures["early_stop_fraction"] > 0.15 > 0.02 > clean["early_stop_fraction"]

    drift = summarise(*simulate({"recording_noise_sd": 0.6, "recording_noise_shared": 0.0})[:2])
    assert drift["residual_ac_1_period"] > clean["residual_ac_1_period"] + 0.3
    assert drift["residual_sd"] > clean["residual_sd"] + 0.1

    shifts = summarise(*simulate({"level_shift_rate": 0.03, "level_shift_sd": 1.0})[:2])
    assert shifts["half_shift_q90"] > 2 * clean["half_shift_q90"]

    stockouts = summarise(*simulate({"stockout_rate": 0.1})[:2])
    assert stockouts["low_fraction"] > clean["low_fraction"] + 0.05


def test_summary_recovers_the_season():
    stats = summarise(*simulate({"season_amplitude": 1.5, "season_peak_month": 10.0, "incidence_anomaly_sd": 0.1})[:2])
    assert 9.5 < stats["season_peak_month"] < 10.5
    assert 2.4 < stats["season_log_range"] < 3.6  # twice the amplitude


def test_split_holds_out_the_last_year(tmp_path):
    df, _ = make_frame(n_parents=1, per_parent=2)
    path = tmp_path / "data.csv"
    df.assign(disease_cases=1).to_csv(path, index=False)
    subprocess.run([sys.executable, ROOT / "scripts" / "split_calibration.py", path], check=True, capture_output=True)
    calibration, test = pd.read_csv(tmp_path / "data_calibration.csv"), pd.read_csv(tmp_path / "data_test.csv")
    assert test["time_period"].nunique() == 52 and calibration["time_period"].nunique() == 52
    assert calibration["time_period"].max() < test["time_period"].min()


def test_shared_gaps_hit_the_facilities_of_a_parent_together():
    out, parents, _ = simulate({"shared_gap_rate": 0.3, "shared_gap_share": 0.9})
    missing = out.assign(parent=out["location"].map(parents), gone=out["disease_cases"].isna())
    share = missing.groupby(["parent", "time_period"])["gone"].mean()
    # A parent-week is either hit, with most of its facilities missing, or not hit at all.
    assert 0.03 < (share > 0.6).mean() < 0.15 and ((share > 0.0) & (share <= 0.6)).mean() < 0.01
    clean = simulate({})[0]
    assert not clean["disease_cases"].isna().any()


def test_truth_summary_measures_the_gap_and_the_true_season():
    from malaria_sim.summary import month_shares, truth_summary

    periods = [f"{(d := date(2022, 1, 3) + timedelta(weeks=i)).isocalendar().year}-W{d.isocalendar().week:02d}" for i in range(156)]
    months, share = month_shares(periods)
    assert months[0] == "2022-01" and months[-1] == "2024-12" and np.allclose(share.sum(axis=0), 1)
    season = np.exp(1.5 * np.cos(2 * np.pi * (np.array([int(m[5:]) for m in months]) - 10.5) / 12))
    truth = np.outer([100.0, 400.0, 900.0], season)
    reported = truth * np.array([[0.5], [0.8], [1.0]])
    reported[1, 6:12] = 0.0  # half a year of silence in one parent
    stats = truth_summary(reported, truth, months)
    assert 0.8 < stats["gap_ratio"] < 0.9
    assert abs(stats["gap_parent_q10"] - 0.55) < 0.1 and stats["gap_parent_q90"] > 0.9
    assert abs(stats["gap_low_fraction"] - 6 / 108) < 0.01
    assert abs(stats["truth_season_peak_month"] - 11.0) < 0.3  # month 10.5 of the cosine is mid-November
    assert abs(stats["truth_season_log_range"] - 3.0) < 0.2
    known = np.ones(truth.shape, dtype=bool)
    known[1, 6:12] = False
    assert truth_summary(reported, truth, months, known)["gap_low_fraction"] == 0.0
