"""Observation noise: expected reported cases to observed counts.

Negative binomial counts around the expected value (``dispersion`` is the size; smaller is noisier), with
occasional data-entry outliers multiplied by ``outlier_factor``. Periods that were not reported are missing.
"""

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..context import Context
from ..priors import Params

NAME = "noise"
INPUTS = ("expected_reported", "is_reported")
OUTPUTS = ("cases",)


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    mean = jnp.maximum(inputs["expected_reported"], 1e-6)
    counts = numpyro.sample("counts", dist.NegativeBinomial2(mean, jnp.broadcast_to(p("dispersion"), mean.shape)))
    outlier = numpyro.sample("outliers", dist.Bernoulli(jnp.broadcast_to(p("outlier_rate"), mean.shape)))
    counts = jnp.where(outlier.astype(bool), jnp.round(counts * p("outlier_factor")), counts)
    return {"cases": jnp.where(inputs["is_reported"], counts.astype(float), jnp.nan)}, {}
