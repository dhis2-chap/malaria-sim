"""Interventions: how vector control and chemoprevention change the transmission parameters.

- **Insecticide-treated nets (ITNs)**, distributed in mass campaigns every ``itn_interval_years`` from
  ``itn_first_year`` (0 means none) to a share ``itn_coverage`` of people (varies between facilities). Effective
  coverage decays with half-life ``itn_half_life_years`` (attrition and insecticide loss). Covered people get
  ``itn_biting_reduction`` fewer bites, and mosquito mortality rises by ``itn_mortality_increase`` times the
  effective coverage.
- **Seasonal malaria chemoprevention (SMC)**, given in a window of months each year (the window may wrap the
  new year) from ``smc_start_year`` (0 means none); it prevents a share ``smc_effect`` of infections in the
  catchment while it lasts.
"""

import jax.numpy as jnp

from ..context import Context
from ..priors import Params

NAME = "interventions"
INPUTS: tuple[str, ...] = ()
OUTPUTS = ("biting_multiplier", "mosquito_mortality_multiplier", "infection_protection")


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    shape = (ctx.n_facilities, ctx.n_periods)
    years = jnp.asarray(ctx.decimal_years)[None, :]

    first = p("itn_first_year")
    since = years - first
    since_campaign = jnp.mod(since, p("itn_interval_years"))
    decay = jnp.exp(-jnp.log(2) * since_campaign / p("itn_half_life_years"))
    coverage = jnp.where((first > 0) & (since >= 0), p("itn_coverage") * decay, 0.0)
    biting = 1 - coverage * p("itn_biting_reduction")
    mortality = 1 + coverage * p("itn_mortality_increase")

    months = jnp.asarray(ctx.months)[None, :]
    first_month, last_month = p("smc_first_month"), p("smc_last_month")
    in_window = jnp.where(
        first_month <= last_month,
        (months >= first_month) & (months <= last_month),
        (months >= first_month) | (months <= last_month),
    )
    start = p("smc_start_year")
    active = in_window & (start > 0) & (jnp.asarray(ctx.years)[None, :] >= start)
    protection = jnp.where(active, p("smc_effect"), 0.0)

    outputs = {
        "biting_multiplier": jnp.broadcast_to(biting, shape),
        "mosquito_mortality_multiplier": jnp.broadcast_to(mortality, shape),
        "infection_protection": jnp.broadcast_to(protection, shape),
    }
    return outputs, {}
