"""Interventions: how vector control and chemoprevention change the transmission parameters.

- **Insecticide-treated nets (ITNs)**, distributed in mass campaigns every ``itn_interval_years`` from
  ``itn_first_year`` (0 means none) to a share ``itn_coverage`` of people (varies between facilities, or the
  covariate of that name when the data has one: a measured share per location). Effective
  coverage decays with half-life ``itn_half_life_years`` (attrition and insecticide loss). Covered people get
  ``itn_biting_reduction`` fewer bites, and mosquito mortality rises by ``itn_mortality_increase`` times the
  effective coverage.
- **Indoor residual spraying (IRS)** of the share ``irs_sprayed_fraction`` of locations with the highest
  ``irs_priority`` (varies between locations, typically spatially smooth, so whole areas are sprayed), plus
  ``irs_priority_temperature`` times the location's standardised mean temperature and
  ``irs_priority_rainfall`` times its standardised mean rainfall (programmes target the warmest or wettest,
  most malarious areas). The
  programme rolls out from ``irs_start_year`` (0 means none): the location with the highest priority starts that
  year and the lowest-priority sprayed one ``irs_rollout_years`` later. Spraying ends for all after
  ``irs_stop_year`` (0 means never). Each year has a spray round in each of ``irs_round_months``, later by
  ``irs_round_delay`` months where a place's rounds are delayed; from ``irs_change_year`` (0 means never) the
  rounds are in ``irs_round_months_after`` and have ``irs_effect_after`` times the effect; the product before
  is of class ``irs_product`` and the one after of class ``irs_product_after`` (0 to 2), each class with its own
  effect ``irs_product_effects`` (programmes move
  their rounds and change insecticide, and products differ widely). A round reaches a
  share ``irs_coverage`` of houses (or the location's ``irs_coverage`` covariate when the data has one, which
  also scales where spraying reaches at all); the insecticide's effect then decays with time constant
  ``irs_decay_months``. At full effect mosquito mortality rises by ``irs_mortality_increase`` times and biting
  falls by ``irs_biting_reduction``. When spraying stops, transmission returns to a population whose clinical
  immunity has waned (see ``dynamics``), so cases can rebound above their level before spraying.
- **Seasonal malaria chemoprevention (SMC)**, given in a window of months each year (the window may wrap the
  new year) from ``smc_start_year`` (0 means none); it prevents a share ``smc_effect`` of infections in the
  catchment while it lasts, times the location's ``smc_coverage`` when the data has one (SMC is given in some
  regions only). Without that covariate it is given in the share ``smc_fraction`` of locations with the highest
  ``smc_priority`` (spatially smooth, so whole areas get it) plus ``smc_priority_temperature`` and
  ``smc_priority_rainfall`` times the standardised mean temperature and rainfall, as for spraying; the default fraction is 1, everywhere.

  SMC is given to children, and surveys examine children, so a survey in an SMC area finds less than the
  prevalence of all ages suggests. ``smc_child_protection`` is the share by which SMC lowers prevalence in
  children: the share of their infections prevented (the catchment's share divided by
  ``smc_child_infection_share``, the part of all infections that children eligible for SMC would have had, and
  at most 0.95), averaged over the recent past with time constant ``smc_prevalence_memory_days``, since
  prevalence follows infections with a delay. ``dynamics`` uses it for the under-five prevalences.
"""

import jax
import jax.numpy as jnp

from ..context import Context
from ..priors import Params

NAME = "interventions"
INPUTS: tuple[str, ...] = ()
OUTPUTS = ("biting_multiplier", "mosquito_mortality_multiplier", "infection_protection", "irs_effect", "itn_coverage",
           "smc_child_protection", "irs_sprayed", "irs_product")
N_PRODUCTS = 3  # classes of spray product (irs_product_effects)


def warmth(ctx: Context) -> jnp.ndarray:
    """Each location's mean temperature, standardised over the locations."""
    temperature = jnp.asarray(ctx.data["mean_temperature"]).mean(axis=1)
    return (temperature - temperature.mean()) / jnp.maximum(temperature.std(), 1e-6)


def wetness(ctx: Context) -> jnp.ndarray:
    """Each location's mean rainfall, standardised over the locations."""
    rainfall = jnp.asarray(ctx.data["rainfall"]).mean(axis=1)
    return (rainfall - rainfall.mean()) / jnp.maximum(rainfall.std(), 1e-6)


def smc_where(ctx: Context, p: Params) -> jnp.ndarray:
    """The share of people SMC is given to in each location, (facilities,): the ``smc_coverage`` covariate, or 1
    in the ``smc_fraction`` of locations with the highest priority and 0 elsewhere."""
    fraction = p("smc_fraction")
    # Drawn even when the covariate decides, so that a world is the same with and without the covariate.
    priority = (p.per_facility("smc_priority") + p("smc_priority_temperature") * warmth(ctx)
                + p("smc_priority_rainfall") * wetness(ctx))
    if "smc_coverage" in ctx.data:
        return jnp.asarray(ctx.data["smc_coverage"])[:, 0]
    return jnp.where((priority >= jnp.quantile(priority, 1 - fraction)) & (fraction > 0), 1.0, 0.0)


def irs_effect(ctx: Context, p: Params) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Share of the full IRS effect in each location and period, (facilities, periods); beside it what a
    programme has on record: the share of houses sprayed in the latest round while the place is under spraying
    (0 otherwise), and the class of the product used, from 1 (0 where there is no spraying)."""
    # Programmes spray where malaria is worst: warmer places first, by irs_priority_temperature per standardised
    # unit of mean temperature (0: the priority field alone).
    priority = (p.per_facility("irs_priority") + p("irs_priority_temperature") * warmth(ctx)
                + p("irs_priority_rainfall") * wetness(ctx))
    fraction = p("irs_sprayed_fraction")
    threshold = jnp.quantile(priority, 1 - fraction)
    sprayed = (priority >= threshold) & (fraction > 0)
    # Rank among the sprayed locations: 0 for the highest priority, 1 for the lowest sprayed.
    rank = jnp.clip((priority.max() - priority) / jnp.maximum(priority.max() - threshold, 1e-9), 0, 1)
    start = p("irs_start_year") + p("irs_rollout_years") * rank
    stop = jnp.where(p("irs_stop_year") > 0, p("irs_stop_year") + 1.0, jnp.inf)

    years = jnp.asarray(ctx.decimal_years)[None, :]
    # A place's rounds may come later than planned (funds, logistics), by irs_round_delay months.
    month = jnp.mod(years, 1.0) * 12 + 1 - p.per_facility("irs_round_delay")[:, None]  # 1.0 on 1 January
    change = jnp.where(p("irs_change_year") > 0, p("irs_change_year"), jnp.inf)

    def effect(round_months, first, end, strength):
        rounds = jnp.atleast_1d(jnp.asarray(round_months, dtype=float))
        months_since = jnp.min(jnp.mod(month[..., None] - rounds, 12.0), axis=-1)  # since the latest round month
        last_round = years - months_since / 12
        active = (sprayed[:, None] & (p("irs_start_year") > 0) & (last_round >= jnp.maximum(start[:, None], first))
                  & (last_round < jnp.minimum(stop, end)))
        return jnp.where(active, strength * p("irs_coverage") * jnp.exp(-months_since / p("irs_decay_months")), 0.0), active

    # From irs_change_year the programme sprays in other months and with another product (irs_effect_after
    # times the effect). What is left of the last round before the change is dropped; it is small by then.
    # Products come in classes (organophosphate, clothianidin, pyrethroid or carbamate, say) that differ in what
    # they do to the local mosquitoes: irs_product_effects, by class; the classes are labels for the record.
    by_class = jnp.stack([jnp.asarray(v, dtype=float) for v in p("irs_product_effects")])
    first, second = (jnp.asarray(p(name), dtype=int) for name in ("irs_product", "irs_product_after"))
    before, was = effect(p("irs_round_months"), -jnp.inf, change, by_class[first])
    after, now = effect(p("irs_round_months_after"), change, jnp.inf, by_class[second] * p("irs_effect_after"))
    product = jnp.where(now, second + 1, jnp.where(was, first + 1, 0))
    return jnp.maximum(before, after), (was | now) * p("irs_coverage"), product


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
    irs, sprayed, product = irs_effect(ctx, p)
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
    protection = jnp.where(active, p("smc_effect"), 0.0) * smc_where(ctx, p)[:, None]  # only where it is given
    protection = jnp.broadcast_to(protection, shape)
    child_now = jnp.minimum(protection / p("smc_child_infection_share"), 0.95)
    keep = jnp.exp(-jnp.asarray(ctx.days, dtype=float) / p("smc_prevalence_memory_days"))

    def remember(previous, now):
        value = now[1] * previous + (1 - now[1]) * now[0]
        return value, value

    last_child, child = jax.lax.scan(remember, state["smc_child_protection"] if state else jnp.zeros(shape[0]),
                                     (child_now.T, keep))

    outputs = {
        "biting_multiplier": jnp.broadcast_to(biting, shape),
        "mosquito_mortality_multiplier": jnp.broadcast_to(mortality, shape),
        "infection_protection": protection,
        "smc_child_protection": child.T,
        "irs_effect": jnp.broadcast_to(irs, shape),
        "irs_sprayed": jnp.broadcast_to(sprayed, shape),  # what a programme's record holds, without the product's effect
        "irs_product": jnp.broadcast_to(product, shape).astype(float),
        "itn_coverage": jnp.broadcast_to(coverage, shape),  # effective net coverage, for forecasters to see
    }
    return outputs, {"smc_child_protection": last_child}
