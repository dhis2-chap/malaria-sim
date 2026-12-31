"""The dataset as the modules see it: facilities by periods, with the time axis precomputed."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .space import Grid, distance_km, spatial_normal


def period_start(period: str) -> date:
    """Start date of a period label: ``YYYY-MM`` (month), ``YYYY-Www`` or ``start/end`` (week), ``YYYY-MM-DD``
    (day)."""
    if is_daily(period):
        return date.fromisoformat(period)
    if "/" in period:
        return date.fromisoformat(period.split("/")[0])
    if "-W" in period:
        year, week = period.split("-W")
        return date.fromisocalendar(int(year), int(week), 1)
    year, month = period.split("-")
    return date(int(year), int(month), 1)


def is_daily(period: str) -> bool:
    return "/" not in period and "-W" not in period and period.count("-") == 2


def periods_per_year(period: str) -> float:
    """12 for monthly periods, 365.25 / 7 for weekly ones, 365.25 for daily ones."""
    if is_daily(period):
        return 365.25
    return 365.25 / 7 if "/" in period or "-W" in period else 12.0


COVARIATES = ("rainfall", "mean_temperature", "population", "incidence_shape", "urban_share", "periurban_share",
              "built_share", "water_share", "lift_m", "relief_m", "valley_share", "improved_housing", "travel_minutes",
              "habitat_multiplier", "smc_coverage", "itn_coverage", "irs_coverage",
              "gambiae", "arabiensis", "funestus", "melas")


@dataclass
class Context:
    """Facilities (rows) by periods (columns).

    ``data`` holds the covariates as arrays of shape (facilities, periods). ``period_offset`` counts the periods
    simulated before the first one here, so a simulation continued from a checkpoint keeps its clock.
    ``parents`` names each facility's parent (district), for modules that group facilities. ``grid`` places the
    facilities on a regular grid (``space.Grid``), when they are its cells: spatial variation and travel are then
    computed on the grid instead of from the distances between facilities.
    """

    locations: list[str]
    coords: np.ndarray
    periods: list[str]
    data: dict[str, np.ndarray]
    period_offset: int = 0
    parents: list[str] | None = None
    grid: Grid | None = None

    @classmethod
    def from_frame(cls, df: pd.DataFrame, coords: dict[str, tuple[float, float]] | None, period_offset: int = 0,
                   parents: dict[str, str] | None = None) -> "Context":
        """``coords`` may be ``None`` when no module uses distances; the covariates are those ``df`` has."""
        df = df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str))
        for name, mapping in (("polygon", coords), ("parent", parents)):
            missing = sorted(set(df["location"]) - set(mapping)) if mapping is not None else []
            if missing:
                raise ValueError(f"no {name} for locations {missing[:5]}{'...' if len(missing) > 5 else ''}")
        locations = sorted(df["location"].unique())
        periods = sorted(df["time_period"].unique())
        if len(df) != len(locations) * len(periods) or df.duplicated(["location", "time_period"]).any():
            raise ValueError("every facility needs exactly one row for every period")
        wide = {name: df.pivot(index="location", columns="time_period", values=name).loc[locations, periods].to_numpy(float)
                for name in COVARIATES if name in df.columns}
        points = np.array([coords[loc] for loc in locations]) if coords is not None else np.full((len(locations), 2), np.nan)
        return cls(locations, points, periods, wide, period_offset,
                   [str(parents[loc]) for loc in locations] if parents is not None else None)

    @property
    def n_facilities(self) -> int:
        return len(self.locations)

    @property
    def n_periods(self) -> int:
        return len(self.periods)

    @property
    def parent_index(self) -> tuple[np.ndarray, int]:
        """Each facility's parent as an index, and the number of parents; one shared parent when none are given."""
        if self.parents is None:
            return np.zeros(self.n_facilities, dtype=int), 1
        names, index = np.unique(self.parents, return_inverse=True)
        return index, len(names)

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
        if self.per_year == 365.25:
            return 1
        return 30 if self.per_year == 12 else 7

    @property
    def starts(self) -> list[date]:
        return [period_start(p) for p in self.periods]

    @property
    def days(self) -> np.ndarray:
        """Length of each period in days."""
        starts = self.starts
        last = starts[-1]
        if self.per_year == 365.25:
            return np.ones(len(starts))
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

    @property
    def n_spatial_white(self) -> int:
        """Number of standard normals ``spatial_field`` takes."""
        return self.grid.n_white if self.grid is not None else self.n_facilities

    def spatial_field(self, range_km, white_noise):
        """A smooth unit-variance field over the facilities, squared-exponential with length scale ``range_km``."""
        if self.grid is not None:
            return self.grid.field(range_km, white_noise)
        return spatial_normal(self.distances(), range_km, white_noise)
