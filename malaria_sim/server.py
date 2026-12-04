"""HTTP API behind the web front end in ``web/``: read the priors, edit them and simulate worlds.

Run with ``uv run --group web uvicorn malaria_sim.server:app --reload`` and start the front end with
``npm run dev`` in ``web/``. If ``web/dist`` exists (``npm run build``), it is served at ``/`` as well.

Covariates are generated with ``scripts/make_covariates.py`` from the settings the front end sends, so the
same arguments describe both.
"""

import argparse
import importlib.util
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpyro
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from numpyro import handlers
from pydantic import BaseModel, Field

from .config import PRIORS_DIR, default_priors, merge_priors
from .model import simulate_dataset
from .priors import is_varying, sample_spec

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"
WEB_DIST = ROOT / "web" / "dist"

# Outputs sent to the front end, by facility and period. The rest of the ``true_*`` columns are available on request.
DEFAULT_SERIES = ("disease_cases", "true_incidence", "true_clinical_incidence", "true_prevalence", "true_eir",
                  "true_expected_reported", "true_habitat", "true_mosquito_mortality", "true_biting_rate",
                  "true_is_reported", "true_biting_multiplier", "true_mosquito_mortality_multiplier",
                  "true_infection_protection", "true_irs_effect")
COVARIATES = ("rainfall", "mean_temperature", "population")
MAX_FACILITY_PERIODS = 200 * 520  # keeps a request to a few seconds per world
MAX_WORLDS = 12

# JAX tracing is not safe to share between threads; requests are simulated one at a time.
_lock = threading.Lock()


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_covariates = _load_script("make_covariates")


# ---------------------------------------------------------------------------------------------------------------
# Priors and their documentation


def _parse_prior_comments(path: Path) -> tuple[str, dict[str, str]]:
    """The file's header comment and each top-level parameter's comments (on its line and its indented lines)."""
    header: list[str] = []
    help_text: dict[str, list[str]] = {}
    current = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        top = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", line)
        comment = line.split("#", 1)[1].strip() if "#" in line else ""
        if line.startswith("#"):
            if current is None:
                header.append(comment)
            continue
        if top:
            current = top.group(1)
            help_text[current] = [comment] if comment else []
        elif current and comment:
            help_text[current].append(comment)
    return " ".join(header), {name: " ".join(lines) for name, lines in help_text.items()}


def _presets() -> dict[str, dict]:
    presets = {"defaults": {}}
    for path in sorted(EXAMPLES_DIR.glob("*.yaml")):
        presets[path.stem] = yaml.safe_load(path.read_text()) or {}
    return presets


def _covariate_defaults() -> dict[str, Any]:
    parser_args = vars(_covariate_namespace({}))
    parser_args.pop("out_prefix", None)
    return parser_args


def _covariate_namespace(settings: dict) -> argparse.Namespace:
    import sys

    argv, sys.argv = sys.argv, ["make_covariates", "unused"]
    try:
        args = make_covariates.parse_args()
    finally:
        sys.argv = argv
    for key, value in settings.items():
        if not hasattr(args, key):
            raise HTTPException(400, f"unknown covariate setting {key!r}")
        setattr(args, key, value)
    return args


# ---------------------------------------------------------------------------------------------------------------
# Requests


class CovariateSettings(BaseModel):
    n_facilities: int = Field(30, ge=1, le=300)
    period: str = "month"
    n_years: int = Field(6, ge=1, le=30)
    start: str = "2015-01"
    seed: int = 0
    extra: dict[str, Any] = Field(default_factory=dict, description="other make_covariates arguments, by name")


class SimulateRequest(BaseModel):
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict, description="{module: {parameter: spec}}")
    covariates: CovariateSettings = Field(default_factory=CovariateSettings)
    first_seed: int = 0
    n_worlds: int = Field(3, ge=1, le=MAX_WORLDS)
    series: list[str] | None = None


class PriorSamplesRequest(BaseModel):
    spec: Any
    n: int = Field(2000, ge=10, le=20000)
    seed: int = 0


# ---------------------------------------------------------------------------------------------------------------
# Simulation helpers


def _make_covariates(settings: CovariateSettings) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    args = _covariate_namespace({"n_facilities": settings.n_facilities, "period": settings.period,
                                 "n_years": settings.n_years, "start": settings.start, "seed": settings.seed,
                                 **settings.extra})
    if args.period not in ("month", "week"):
        raise HTTPException(400, "period must be 'month' or 'week'")
    rng = np.random.default_rng(args.seed)
    cal = make_covariates.make_calendar(args)
    facilities = make_covariates.place_facilities(args, rng)
    n = len(facilities)
    if n * len(cal) > MAX_FACILITY_PERIODS:
        raise HTTPException(400, f"{n} facilities x {len(cal)} periods is too large for the web app; "
                                 f"keep it under {MAX_FACILITY_PERIODS}")
    values = {
        "rainfall": make_covariates.rainfall(facilities["lat"].to_numpy(), cal, args, rng),
        "mean_temperature": make_covariates.temperature(n, cal, args, rng),
        "population": make_covariates.population(n, cal, args, rng),
    }
    df = pd.DataFrame({
        "time_period": np.tile(cal["label"].to_numpy(), n),
        "location": np.repeat(facilities["location"].to_numpy(), len(cal)),
        **{name: v.ravel().round(2) for name, v in values.items()},
    })
    coords = {row.location: (float(row.lat), float(row.lon)) for row in facilities.itertuples()}
    return df, coords, facilities


def _matrix(frame: pd.DataFrame, column: str, locations: list[str], periods: list[str]) -> list[list[float | None]]:
    wide = frame.pivot(index="location", columns="time_period", values=column).loc[locations, periods].to_numpy(float)
    rounded = np.vectorize(lambda x: float(f"{x:.4g}"), otypes=[float])(wide) if wide.size else wide
    return [[None if np.isnan(x) else x for x in row] for row in rounded]


def _world_summary(world: dict) -> list[dict]:
    """Drawn parameter values: scalars as they are, per-facility values as median and range."""
    rows = []
    for name, value in sorted(world.items()):
        value = np.asarray(value)
        if name.endswith((".own", ".spatial")):
            continue
        if value.ndim == 0:
            rows.append({"name": name, "value": float(value)})
        else:
            rows.append({"name": name, "median": float(np.median(value)), "min": float(value.min()),
                         "max": float(value.max())})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# App

app = FastAPI(title="malaria-sim")


@app.get("/api/config")
def config() -> dict:
    priors = default_priors()
    modules = {}
    for module, params in priors.items():
        description, help_text = _parse_prior_comments(PRIORS_DIR / f"{module}.yaml")
        modules[module] = {
            "description": description,
            "params": {name: {"spec": spec, "help": help_text.get(name, "")} for name, spec in params.items()},
        }
    order = ["climate", "interventions", "dynamics", "reporting", "noise"]
    return {
        "modules": {name: modules[name] for name in sorted(modules, key=lambda m: order.index(m) if m in order else 99)},
        "presets": _presets(),
        "covariate_defaults": _covariate_defaults(),
        "series": list(DEFAULT_SERIES),
    }


@app.post("/api/prior_samples")
def prior_samples(request: PriorSamplesRequest) -> dict:
    """Draws from one spec, to show what a prior looks like. For a varying spec, draws of its ``value``."""
    spec = request.spec["value"] if is_varying(request.spec) else request.spec
    if not isinstance(spec, dict):
        return {"samples": [float(np.asarray(spec, dtype=float).ravel()[0])] if np.ndim(spec) == 0 else []}

    def model():
        with numpyro.plate("draws", request.n):
            return sample_spec(spec, "x")

    try:
        with _lock:
            values = handlers.seed(model, rng_seed=request.seed)()
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(400, str(error)) from error
    values = np.broadcast_to(np.asarray(values, dtype=float), (request.n,))
    return {"samples": [float(f"{x:.5g}") for x in values]}


@app.post("/api/simulate")
def simulate(request: SimulateRequest) -> dict:
    try:
        priors = merge_priors(default_priors(), request.overrides)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    df, coords, facilities = _make_covariates(request.covariates)
    locations = sorted(df["location"].unique())
    periods = sorted(df["time_period"].unique())
    series = request.series or list(DEFAULT_SERIES)

    worlds = []
    for seed in range(request.first_seed, request.first_seed + request.n_worlds):
        try:
            with _lock:
                simulated, checkpoint = simulate_dataset(df, coords, priors, seed, truth=True)
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(400, f"world {seed}: {error}") from error
        unknown = [s for s in series if s not in simulated.columns]
        if unknown:
            raise HTTPException(400, f"unknown series {unknown}")
        worlds.append({
            "seed": seed,
            "series": {name: _matrix(simulated, name, locations, periods) for name in series},
            "params": _world_summary(checkpoint["world"]),
        })

    facility_rows = facilities.set_index("location").loc[locations]
    return {
        "periods": periods,
        "locations": locations,
        "coords": [[float(lat), float(lon)] for lat, lon in facility_rows[["lat", "lon"]].to_numpy()],
        "covariates": {name: _matrix(df, name, locations, periods) for name in COVARIATES},
        "worlds": worlds,
    }


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
