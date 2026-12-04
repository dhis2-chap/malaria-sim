"""The NumPyro model that chains the modules, and running it on a dataset of facilities by periods.

A run draws one world (every site marked ``world`` by ``priors``) and simulates the periods in the dataset.
It returns a **checkpoint**: the world and every module's state after the last period. Passing the checkpoint
to the next run continues the same world from where it stopped, with the same parameter values and
transmission state, and with fresh per-period randomness.
"""

import json
from pathlib import Path
from types import ModuleType

import jax
import numpy as np
import pandas as pd
from numpyro import handlers

from .context import Context
from .modules import DEFAULT_PIPELINE
from .priors import Params


def model(ctx: Context, priors: dict, pipeline: tuple[ModuleType, ...] = DEFAULT_PIPELINE, state: dict | None = None):
    arrays: dict = {}
    states: dict = {}
    for module in pipeline:
        missing = set(module.INPUTS) - set(arrays)
        if missing:
            raise ValueError(f"module {module.NAME} needs {sorted(missing)}, which no earlier module produces")
        with handlers.scope(prefix=module.NAME, divider="."):
            outputs, states[module.NAME] = module.run(
                ctx, Params(module.NAME, priors.get(module.NAME, {}), ctx), arrays, (state or {}).get(module.NAME)
            )
        if set(outputs) != set(module.OUTPUTS):
            raise ValueError(f"module {module.NAME} returned {sorted(outputs)}, expected {sorted(module.OUTPUTS)}")
        arrays.update(outputs)
    return arrays, states


def run(ctx: Context, priors: dict, seed: int, checkpoint: dict | None = None,
        pipeline: tuple[ModuleType, ...] = DEFAULT_PIPELINE) -> tuple[dict, dict]:
    """Simulate ``ctx``; returns every module's outputs (facilities by periods) and a checkpoint."""
    fn = handlers.seed(model, rng_seed=seed)
    state = None
    if checkpoint:
        if checkpoint["locations"] != ctx.locations:
            raise ValueError("the checkpoint is for a different set of facilities")
        fn = handlers.substitute(fn, data=checkpoint["world"])
        state = checkpoint["state"]
    with handlers.trace() as trace:
        arrays, states = fn(ctx, priors, pipeline, state)
    world = {name: site["value"] for name, site in trace.items()
             if site["type"] == "sample" and (site.get("infer") or {}).get("world")}
    if checkpoint:
        world = {**checkpoint["world"], **world}
    new_checkpoint = {
        "locations": ctx.locations,
        "last_period": ctx.periods[-1],
        "next_offset": ctx.period_offset + ctx.n_periods,
        "world": world,
        "state": states,
    }
    return {name: np.asarray(value) for name, value in arrays.items()}, new_checkpoint


def save_checkpoint(checkpoint: dict, path: str | Path) -> None:
    arrays = {f"world/{name}": np.asarray(value) for name, value in checkpoint["world"].items()}
    for module, state in checkpoint["state"].items():
        arrays.update({f"state/{module}/{name}": np.asarray(value) for name, value in state.items()})
    meta = {key: checkpoint[key] for key in ("locations", "last_period", "next_offset")}
    np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)


def load_checkpoint(path: str | Path) -> dict:
    with np.load(path) as data:
        checkpoint = json.loads(str(data["__meta__"]))
        checkpoint["world"] = {}
        checkpoint["state"] = {}
        for key in data.files:
            if key.startswith("world/"):
                checkpoint["world"][key[len("world/"):]] = jax.numpy.asarray(data[key])
            elif key.startswith("state/"):
                _, module, name = key.split("/", 2)
                checkpoint["state"].setdefault(module, {})[name] = jax.numpy.asarray(data[key])
    return checkpoint


def simulate_dataset(df: pd.DataFrame, coords: dict | None, priors: dict, seed: int, checkpoint: dict | None = None,
                     truth: bool = False, pipeline: tuple[ModuleType, ...] = DEFAULT_PIPELINE,
                     parents: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Simulate ``disease_cases`` where it is missing; rows that already have a value keep it.

    With ``truth``, every module's outputs are added as columns, prefixed ``true_``. ``parents`` maps each
    location to its parent, for pipelines that group facilities (``LATENT_PIPELINE``).
    """
    df = df.assign(location=df["location"].astype(str), time_period=df["time_period"].astype(str))
    if checkpoint and not (df["time_period"] > checkpoint["last_period"]).all():
        raise ValueError(f"a continued simulation must start after the checkpoint's last period, {checkpoint['last_period']}")
    ctx = Context.from_frame(df, coords, period_offset=checkpoint["next_offset"] if checkpoint else 0, parents=parents)
    arrays, new_checkpoint = run(ctx, priors, seed, checkpoint, pipeline)

    out = df.sort_values(["location", "time_period"]).reset_index(drop=True)
    if "disease_cases" not in out.columns:
        out["disease_cases"] = np.nan
    # Rows are sorted by location then period, the same order as the flattened (facilities, periods) arrays.
    simulated = arrays["cases"].reshape(-1)
    out["disease_cases"] = np.where(out["disease_cases"].isna(), simulated, out["disease_cases"])
    if truth:
        for name, values in arrays.items():
            if name != "cases":
                out[f"true_{name}"] = np.asarray(values, dtype=float).reshape(-1)
    return out, new_checkpoint
