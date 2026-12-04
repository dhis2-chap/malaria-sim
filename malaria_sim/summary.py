"""Summary statistics of facility case counts, for calibrating reporting without climate.

Real exports often cannot tell a reported zero from a missing report, so missing values count as zero here, for
observed and simulated data alike.

Facilities with the same parent share the shape of their incidence over time. A facility's **expected** count in
a period is therefore taken from the other facilities of its parent: their total in that period, times the
facility's share of cases overall. What a facility does differently from that expectation is the signal of
reporting, and it does not depend on what drives incidence:

- ``zero_*``: how often a facility reports nothing when cases were expected (completeness, outages);
- ``gap_*``, ``late_start_*``, ``early_stop_*``: runs of zeros through periods where at least ``GAP_EXPECTED``
  cases were expected in total, and how long they last (outages, late starts, closures);
- ``residual_*``, ``half_shift_*``: spread and persistence of log(count / expected) where both are large enough
  (recording noise and its autocorrelation, level shifts, overdispersion);
- ``low_fraction``, ``high_fraction``: counts far below or above expected (stockouts, outliers);
- ``cases_*``, ``never_reported``: the distribution of facility size.

``parent_*`` and ``season_*`` describe the parents' curves (level, season, anomalies), which the latent incidence
module has to reproduce; they mix incidence with whatever reporting the facilities of a parent have in common.
"""

import numpy as np
import pandas as pd

from .context import period_start, periods_per_year

EXPECTED_BINS = ((1, 3), (3, 10), (10, 30), (30, np.inf))
MIN_EXPECTED = 5.0  # a period needs this many expected cases for its count to enter the residuals
GAP_EXPECTED = 20.0  # a run of zeros is a gap when this many cases were expected during it


def facility_grid(df: pd.DataFrame, parents: dict[str, str]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Cases as (facilities, periods) with missing values as zero, each facility's parent as an index, the
    locations and the periods."""
    df = df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str))
    wide = df.pivot(index="location", columns="time_period", values="disease_cases").sort_index().sort_index(axis=1)
    parents = {str(key): str(value) for key, value in parents.items()}
    parent = np.unique([parents[loc] for loc in wide.index], return_inverse=True)[1]
    return np.nan_to_num(wide.to_numpy(float)), parent, list(wide.index), list(wide.columns)


def parent_totals(cases: np.ndarray, parent: np.ndarray) -> np.ndarray:
    totals = np.zeros((parent.max() + 1, cases.shape[1]))
    np.add.at(totals, parent, cases)
    return totals


def expected_cases(cases: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """What each facility would report if it followed the other facilities of its parent."""
    others = parent_totals(cases, parent)[parent] - cases
    share = cases.sum(axis=1) / np.maximum(others.sum(axis=1), 1e-12)
    return others * share[:, None]


def parent_shape(df: pd.DataFrame, parents: dict[str, str], window: int = 5) -> pd.DataFrame:
    """``df`` with a column ``incidence_shape``: the parent's observed total, as a centred moving average over
    ``window`` periods. The latent incidence module then uses it as the curve."""
    cases, parent, locations, periods = facility_grid(df, parents)
    totals = parent_totals(cases, parent)
    kernel = np.ones(window) / window
    padded = np.pad(totals, ((0, 0), (window // 2, window - 1 - window // 2)), mode="edge")
    smooth = np.stack([np.convolve(row, kernel, mode="valid") for row in padded])
    shape = pd.DataFrame(smooth[parent], index=locations, columns=periods).rename_axis("location").reset_index()
    shape = shape.melt(id_vars="location", var_name="time_period", value_name="incidence_shape")
    df = df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str))
    return df.merge(shape, on=["location", "time_period"])


def _zero_runs(cases: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Facility, start, length and expected cases of every run of zeros."""
    zero = (cases == 0).astype(int)
    change = np.diff(np.pad(zero, ((0, 0), (1, 1))), axis=1)
    facility, start = np.nonzero(change == 1)
    end = np.nonzero(change == -1)[1]
    cumulative = np.pad(np.cumsum(expected, axis=1), ((0, 0), (1, 0)))
    return facility, start, end - start, cumulative[facility, end] - cumulative[facility, start]


def _autocorrelation(residual: np.ndarray, valid: np.ndarray, lag: int) -> float:
    if lag < 1 or lag >= residual.shape[1]:
        return float("nan")
    both = valid[:, :-lag] & valid[:, lag:]
    if both.sum() < 30:
        return float("nan")
    return float(np.corrcoef(residual[:, :-lag][both], residual[:, lag:][both])[0, 1])


def _quantiles(prefix: str, values: np.ndarray, qs=(0.1, 0.5, 0.9)) -> dict[str, float]:
    if len(values) == 0:
        return {f"{prefix}_q{round(q * 100)}": float("nan") for q in qs}
    return {f"{prefix}_q{round(q * 100)}": float(np.quantile(values, q)) for q in qs}


def reporting_summary(cases: np.ndarray, parent: np.ndarray, periods: list[str]) -> dict[str, float]:
    """Summary statistics of ``cases`` (facilities by periods; missing values count as zero)."""
    cases = np.nan_to_num(np.asarray(cases, dtype=float))
    m = cases.shape[1]
    per_year = periods_per_year(periods[0])
    per_month = per_year / 12
    years = m / per_year
    expected = expected_cases(cases, parent)
    stats: dict[str, float] = {}

    # Facility size.
    totals = cases.sum(axis=1)
    stats["never_reported"] = float((totals == 0).mean())
    stats.update(_quantiles("cases_log10_per_year", np.log10(totals[totals > 0] / years)))

    # Zeros against what was expected.
    zero = cases == 0
    stats["zero_fraction"] = float(zero.mean())
    for low, high in EXPECTED_BINS:
        cells = (expected >= low) & (expected < high)
        name = f"zero_expected_{low}_{'up' if np.isinf(high) else high}"
        stats[name] = float(zero[cells].mean()) if cells.any() else float("nan")

    # Runs of zeros through periods with cases expected: at the start, at the end, and in between.
    facility, start, length, missed = _zero_runs(cases, expected)
    gap = (missed >= GAP_EXPECTED) & (totals[facility] > 0)
    leading, trailing = gap & (start == 0), gap & (start + length == m)
    interior = gap & ~leading & ~trailing
    reporting = max(int((totals > 0).sum()), 1)
    stats["late_start_fraction"] = float(leading.sum() / reporting)
    stats["late_start_months_q50"] = float(np.median(length[leading]) / per_month) if leading.any() else float("nan")
    stats["early_stop_fraction"] = float(trailing.sum() / reporting)
    stats["gaps_per_facility_year"] = float(interior.sum() / (reporting * years))
    stats.update(_quantiles("gap_months", length[interior] / per_month))
    stats["gap_short_fraction"] = float((length[interior] <= per_month).mean()) if interior.any() else float("nan")

    # log(count / expected) where the facility reported and enough cases were expected.
    valid = (cases > 0) & (expected >= MIN_EXPECTED)
    ratio = np.where(valid, np.log(np.maximum(cases, 1e-12) / np.maximum(expected, 1e-12)), 0.0)
    count = valid.sum(axis=1)
    mean = ratio.sum(axis=1) / np.maximum(count, 1)
    residual = np.where(valid, ratio - mean[:, None], 0.0)
    stats["residual_sd"] = float(residual[valid].std()) if valid.any() else float("nan")
    stats["residual_ac_1_period"] = _autocorrelation(residual, valid, 1)
    for months in (1, 3, 12):
        stats[f"residual_ac_{months}_months"] = _autocorrelation(residual, valid, round(months * per_month))
    half = m // 2
    first, second = valid[:, :half].sum(axis=1), valid[:, half:].sum(axis=1)
    enough = (first >= 8) & (second >= 8)
    shift = np.abs(ratio[:, :half].sum(axis=1) / np.maximum(first, 1) - ratio[:, half:].sum(axis=1) / np.maximum(second, 1))
    stats.update(_quantiles("half_shift", shift[enough], qs=(0.5, 0.9)))
    large = (cases > 0) & (expected >= GAP_EXPECTED)
    stats["low_fraction"] = float((cases[large] < 0.4 * expected[large]).mean()) if large.any() else float("nan")
    stats["high_fraction"] = float((cases[valid] > 4 * expected[valid]).mean()) if valid.any() else float("nan")

    # The parents' curves.
    parent_cases = parent_totals(cases, parent)
    children = np.bincount(parent, minlength=len(parent_cases))
    active = parent_cases.sum(axis=1) > 0
    stats["parent_level_sd"] = float(np.log(parent_cases[active].sum(axis=1) / children[active]).std())
    month = np.array([period_start(p).month for p in periods])
    curve = curve_summary(parent_cases[active], month, per_month)
    stats["season_log_range"], stats["season_peak_month"] = curve["season_log_range"], curve["season_peak_month"]
    for name in ("sd", "ac_1_months", "ac_3_months", "shared"):
        stats[f"parent_anomaly_{name}"] = curve[f"anomaly_{name}"]
    return stats


def curve_summary(parent_cases: np.ndarray, month: np.ndarray, per_month: float) -> dict[str, float]:
    """Season and anomalies of parents' curves ``(parents, periods)``; ``month`` is each period's month of the
    year and ``per_month`` the number of periods a month."""
    relative = parent_cases / np.maximum(parent_cases.mean(axis=1, keepdims=True), 1e-12)
    present = [k for k in range(1, 13) if (month == k).any()]
    profile = np.array([relative[:, month == k].mean() for k in present])
    stats = {"season_log_range": float(np.log(profile.max() / max(profile.min(), 1e-12)))}
    angle = 2 * np.pi * (np.array(present) - 0.5) / 12
    peak = np.arctan2((profile * np.sin(angle)).sum(), (profile * np.cos(angle)).sum()) % (2 * np.pi)
    stats["season_peak_month"] = float(1 + 12 * peak / (2 * np.pi))
    stats["peak_quarter_share"] = float(np.sort(profile)[-max(len(present) // 4, 1):].sum() / profile.sum())
    seasonal = dict(zip(present, profile))
    baseline = parent_cases.mean(axis=1, keepdims=True) * np.array([seasonal[k] for k in month])[None, :]
    anomaly = np.log((parent_cases + 1) / (baseline + 1))
    anomaly = anomaly - anomaly.mean(axis=1, keepdims=True)
    everywhere = np.ones_like(anomaly, dtype=bool)
    stats["anomaly_sd"] = float(anomaly.std())
    stats["anomaly_ac_1_months"] = _autocorrelation(anomaly, everywhere, round(per_month))
    stats["anomaly_ac_3_months"] = _autocorrelation(anomaly, everywhere, round(3 * per_month))
    stats["anomaly_shared"] = float(anomaly.mean(axis=0).var() / max(anomaly.var(), 1e-12))
    return stats


def month_shares(periods: list[str], min_cover: float = 0.9) -> tuple[list[str], np.ndarray]:
    """The months the weekly ``periods`` cover (at least ``min_cover`` of their days) as ``YYYY-MM``, and
    ``(months, periods)``: the share of each week's days that fall in each month."""
    import calendar
    from datetime import timedelta

    rows: dict[str, np.ndarray] = {}
    for j, period in enumerate(periods):
        for k in range(7):
            day = period_start(period) + timedelta(days=k)
            rows.setdefault(f"{day.year}-{day.month:02d}", np.zeros(len(periods)))[j] += 1 / 7
    months = [m for m in sorted(rows) if rows[m].sum() * 7 >= min_cover * calendar.monthrange(int(m[:4]), int(m[5:]))[1]]
    return months, np.stack([rows[m] for m in months])


def truth_summary(reported: np.ndarray, truth: np.ndarray, months: list[str], known: np.ndarray | None = None,
                  min_cases: float = 20.0) -> dict[str, float]:
    """How reported parent totals compare with true ones, both ``(parents, months)``, and the true curves.

    ``gap_*`` describe reported / true: over everything, between parents, in single parent-months (how often
    under a quarter or over 1.25, the spread and month-to-month persistence of its log within a parent) and in a
    parent's high and low months. ``truth_*`` are ``curve_summary`` of the true totals. Parent-months that are
    not ``known`` are left out of the ``gap_*`` statistics."""
    known = np.ones(truth.shape, dtype=bool) if known is None else known
    t, r = np.where(known, truth, 0.0), np.where(known, reported, 0.0)
    stats = {"gap_ratio": float(r.sum() / max(t.sum(), 1e-12))}
    large = t.sum(axis=1) >= min_cases * truth.shape[1]
    ratio = r.sum(axis=1) / np.maximum(t.sum(axis=1), 1e-12)
    stats.update(_quantiles("gap_parent", ratio[large]))
    cell = known & (truth >= min_cases)
    log_ratio = np.where(cell, np.log((reported + 1) / (truth + 1)), 0.0)
    stats["gap_low_fraction"] = float((log_ratio[cell] < np.log(0.25)).mean()) if cell.any() else float("nan")
    stats["gap_high_fraction"] = float((log_ratio[cell] > np.log(1.25)).mean()) if cell.any() else float("nan")
    residual = np.where(cell, log_ratio - log_ratio.sum(axis=1, keepdims=True) / np.maximum(cell.sum(axis=1, keepdims=True), 1), 0.0)
    stats["gap_log_sd"] = float(residual[cell].std()) if cell.any() else float("nan")
    stats["gap_log_ac_1_months"] = _autocorrelation(residual, cell, 1)
    mean = t.sum(axis=1, keepdims=True) / np.maximum(known.sum(axis=1, keepdims=True), 1)
    for name, chosen in (("peak", known & (truth >= 2 * mean)), ("offseason", known & (truth < 0.5 * mean))):
        stats[f"gap_{name}_ratio"] = float(r[chosen].sum() / max(t[chosen].sum(), 1e-12)) if chosen.any() else float("nan")
    month = np.array([int(m[5:]) for m in months])
    active = truth.sum(axis=1) > 0
    stats.update({f"truth_{k}": v for k, v in curve_summary(truth[active], month, 1.0).items()})
    return stats


def summarise(df: pd.DataFrame, parents: dict[str, str]) -> dict[str, float]:
    """Summary statistics of a dataset with ``location``, ``time_period`` and ``disease_cases``."""
    cases, parent, _, periods = facility_grid(df, parents)
    return reporting_summary(cases, parent, periods)
