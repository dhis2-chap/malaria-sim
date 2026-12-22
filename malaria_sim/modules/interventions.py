"""Interventions: how vector control and chemoprevention change the transmission parameters.

- **Insecticide-treated nets (ITNs)**, distributed in mass campaigns every ``itn_interval_years`` from
  ``itn_first_year`` (0 means none) to a share ``itn_coverage`` of people (varies between facilities, or the
  covariate of that name when the data has one: a measured share per location). Effective
  coverage decays with half-life ``itn_half_life_years`` (attrition and insecticide loss). Covered people get
  ``itn_biting_reduction`` fewer bites, and mosquito mortality rises by ``itn_mortality_increase`` times the
  effective coverage.
- **Indoor residual spraying (IRS)** of the share ``irs_sprayed_fraction`` of locations with the highest
  ``irs_priority`` (varies between locations, typically spatially smooth, so whole areas are sprayed), plus
  ``irs_priority_temperature`` times the location's standardised mean temperature (programmes target the
  warmest, most malarious areas). The
  programme rolls out from ``irs_start_year`` (0 means none): the location with the highest priority starts that
  year and the lowest-priority sprayed one ``irs_rollout_years`` later. Spraying ends for all after
  ``irs_stop_year`` (0 means never). Each year has a spray round in each of ``irs_round_months``, reaching a
  share ``irs_coverage`` of houses (or the location's ``irs_coverage`` covariate when the data has one, which
  also scales where spraying reaches at all); the insecticide's effect then decays with time constant
  ``irs_decay_months``. At full effect mosquito mortality rises by ``irs_mortality_increase`` times and biting
  falls by ``irs_biting_reduction``. When spraying stops, transmission returns to a population whose clinical
  immunity has waned (see ``dynamics``), so cases can rebound above their level before spraying.
- **Seasonal malaria chemoprevention (SMC)**, given in a window of months each year (the window may wrap the
  new year) from ``smc_start_year`` (0 means none); it prevents a share ``smc_effect`` of infections in the
  catchment while it lasts, times the location's ``smc_coverage`` when the data has one (SMC is given in some
  regions only).
"""

import jax.numpy as jnp

from ..context import Context
from ..priors import Params

NAME = "interventions"
INPUTS: tuple[str, ...] = ()
OUTPUTS = ("biting_multiplier", "mosquito_mortality_multiplier", "infection_protection", "irs_effect", "itn_coverage")


def irs_effect(ctx: Context, p: Params) -> jnp.ndarray:
    """Share of the full IRS effect in each location and period, (facilities, periods)."""
    priority = p.per_facility("irs_priority")
    # Programmes spray where malaria is worst: warmer places first, by irs_priority_temperature per standardised
    # unit of mean temperature (0: the priority field alone).
    temperature = jnp.asarray(ctx.data["mean_temperature"]).mean(axis=1)
    warmth = (temperature - temperature.mean()) / jnp.maximum(temperature.std(), 1e-6)
    priority = priority + p("irs_priority_temperature") * warmth
    fraction = p("irs_sprayed_fraction")
    threshold = jnp.quantile(priority, 1 - fraction)
    sprayed = (priority >= threshold) & (fraction > 0)
    # Rank among the sprayed locations: 0 for the highest priority, 1 for the lowest sprayed.
    rank = jnp.clip((priority.max() - priority) / jnp.maximum(priority.max() - threshold, 1e-9), 0, 1)
    start = p("irs_start_year") + p("irs_rollout_years") * rank
    stop = jnp.where(p("irs_stop_year") > 0, p("irs_stop_year") + 1.0, jnp.inf)

    years = jnp.asarray(ctx.decimal_years)[None, :]
    month = jnp.mod(years, 1.0) * 12 + 1  # 1.0 on 1 January
    rounds = jnp.atleast_1d(jnp.asarray(p("irs_round_months"), dtype=float))
    months_since = jnp.min(jnp.mod(month[..., None] - rounds, 12.0), axis=-1)  # since the latest round month
    last_round = years - months_since / 12
    active = sprayed[:, None] & (p("irs_start_year") > 0) & (last_round >= start[:, None]) & (last_round < stop)
    return jnp.where(active, p("irs_coverage") * jnp.exp(-months_since / p("irs_decay_months")), 0.0)


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    shape = (ctx.n_facilities, ctx.n_periods)
    years = jnp.asarray(ctx.decimal_years)[None, :]

    first = p("itn_first_year")
    since = years - first
    since_campaign = jnp.mod(since, p("itn_interval_years"))
    decay = jnp.exp(-jnp.log(2) * since_campaign / p("itn_half_life_years"))
    # Campaign coverage per location when the data has it (a programme reaches different shares of different
    # places), otherwise the one sampled parameter, spread between locations by its facility field.
    campaign = jnp.asarray(ctx.data["itn_coverage"])[:, :1] if "itn_coverage" in ctx.data else p("itn_coverage")
    coverage = jnp.where((first > 0) & (since >= 0), campaign * decay, 0.0)
    irs = irs_effect(ctx, p)
    if "irs_coverage" in ctx.data:  # share of houses a spray round reaches, per location
        irs = irs * jnp.asarray(ctx.data["irs_coverage"])[:, :1] / jnp.maximum(p("irs_coverage"), 1e-9)
    biting = (1 - coverage * p("itn_biting_reduction")) * (1 - irs * p("irs_biting_reduction"))
    mortality = (1 + coverage * p("itn_mortality_increase")) * (1 + irs * p("irs_mortality_increase"))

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
    if "smc_coverage" in ctx.data:  # SMC only where it is given (a share of people per location)
        protection = protection * jnp.asarray(ctx.data["smc_coverage"])[:, :1]

    outputs = {
        "biting_multiplier": jnp.broadcast_to(biting, shape),
        "mosquito_mortality_multiplier": jnp.broadcast_to(mortality, shape),
        "infection_protection": jnp.broadcast_to(protection, shape),
        "irs_effect": jnp.broadcast_to(irs, shape),
        "itn_coverage": jnp.broadcast_to(coverage, shape),  # effective net coverage, for forecasters to see
    }
    return outputs, {}
