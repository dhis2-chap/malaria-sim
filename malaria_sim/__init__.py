"""Modular, mechanistic simulator of facility-level malaria surveillance data, written in NumPyro.

The simulation is a pipeline of modules (``malaria_sim.modules``), each with its own priors
(``malaria_sim/priors/<module>.yaml``), so the people who know each part can set its priors independently.
"""

from .config import default_priors, load
from .context import Context, period_start, periods_per_year
from .model import load_checkpoint, model, run, save_checkpoint, simulate_dataset

__all__ = [
    "Context",
    "default_priors",
    "load",
    "load_checkpoint",
    "model",
    "period_start",
    "periods_per_year",
    "run",
    "save_checkpoint",
    "simulate_dataset",
]
