"""The dataset as the modules see it: facilities by periods, with the time axis precomputed."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .space import distance_km


def period_start(period: str) -> date:
    """Start date of a period label: ``YYYY-MM`` (month), ``YYYY-Www`` or ``start/end`` (week)."""
    if "/" in period:
        return date.fromisoformat(period.split("/")[0])
    if "-W" in period:
        year, week = period.split("-W")
        return date.fromisocalendar(int(year), int(week), 1)
    year, month = period.split("-")
    return date(int(year), int(month), 1)


def periods_per_year(period: str) -> float:
    """12 for monthly periods, 365.25 / 7 for weekly ones."""
    return 365.25 / 7 if "/" in period or "-W" in period else 12.0


COVARIATES = ("rainfall", "mean_temperature", "population")


@dataclass
class Context:
    """Facilities (rows) by periods (columns).

    ``data`` holds the covariates as arrays of shape (facilities, periods). ``period_offset`` counts the periods
    simulated before the first one here, so a simulation continued from a checkpoint keeps its clock.
    """

    locations: list[str]
    coords: np.ndarray
    periods: list[str]
    data: dict[str, np.ndarray]
    period_offset: int = 0

    @classmethod
    def from_frame(cls, df: pd.DataFrame, coords: dict[str, tuple[float, float]], period_offset: int = 0) -> "Context":
        df = df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str))
        missing = sorted(set(df["location"]) - set(coords))
        if missing:
            raise ValueError(f"no polygon for locations {missing[:5]}{'...' if len(missing) > 5 else ''}")
        locations = sorted(df["location"].unique())
        periods = sorted(df["time_period"].unique())
        if len(df) != len(locations) * len(periods) or df.duplicated(["location", "time_period"]).any():
            raise ValueError("every facility needs exactly one row for every period")
        wide = {name: df.pivot(index="location", columns="time_period", values=name).loc[locations, periods].to_numpy(float)
                for name in COVARIATES}
        return cls(locations, np.array([coords[loc] for loc in locations]), periods, wide, period_offset)

    @property
    def n_facilities(self) -> int:
        return len(self.locations)

    @property
    def n_periods(self) -> int:
        return len(self.periods)

    @property
    def per_year(self) -> float:
        return periods_per_year(self.periods[0])

    @property
    def per_month(self) -> float:
        return self.per_year / 12

    @property
    def first_year(self) -> int:
        """Number of periods in a year."""
        return round(self.per_year)

    @property
    def steps_per_period(self) -> int:
        """Time steps of the transmission model per period: about one day each."""
        return 30 if self.per_year == 12 else 7

    @property
    def starts(self) -> list[date]:
        return [period_start(p) for p in self.periods]

    @property
    def days(self) -> np.ndarray:
        """Length of each period in days."""
        starts = self.starts
        last = starts[-1]
        if self.per_year == 12:
            after_last = date(last.year + last.month // 12, last.month % 12 + 1, 1)
        else:
            after_last = date.fromordinal(last.toordinal() + 7)
        return np.array([(b - a).days for a, b in zip(starts, starts[1:] + [after_last])], dtype=float)

    @property
    def months(self) -> np.ndarray:
        return np.array([d.month for d in self.starts])

    @property
    def years(self) -> np.ndarray:
        return np.array([d.year for d in self.starts])

    @property
    def decimal_years(self) -> np.ndarray:
        return np.array([d.year + (d.timetuple().tm_yday - 1) / 365.25 for d in self.starts])

    @property
    def elapsed_periods(self) -> np.ndarray:
        """Periods since the start of the simulation, counting those before a checkpoint."""
        return self.period_offset + np.arange(self.n_periods)

    def distances(self) -> np.ndarray:
        return distance_km(self.coords)
