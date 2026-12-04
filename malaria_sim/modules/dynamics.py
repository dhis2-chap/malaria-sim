"""Dynamics: a mechanistic model of P. falciparum transmission between people and mosquitoes.

Climate enters only through the entomological parameters from ``climate``, and interventions only through the
multipliers from ``interventions``. The model runs in steps of about a day, with the inputs held constant
within each period. All compartments are fractions of the facility's catchment population (mosquitoes and
larvae per person).

**Mosquitoes.** Larvae ``L`` hatch from eggs laid by all adult females (``egg_rate``), develop at
``larval_development_rate`` and die at a rate set so that a share ``larval_survival`` would reach adulthood
without crowding, raised by density dependence ``(1 + L / K)``. The carrying capacity ``K`` is the facility's
``larval_capacity`` times the rainfall-driven ``habitat``, with autocorrelated noise. Half the emerging adults
are female. Adult females are susceptible ``Sv``, incubating ``E1-E3`` (three stages, so the extrinsic
incubation period has a realistic, peaked distribution; each stage lasts a third of
1 / ``parasite_development_rate``) or infectious ``Iv``, and die at ``mosquito_mortality`` throughout.
Mosquitoes are infected at ``biting_rate * vector_competence`` times the infectiousness of people.

**People.** Susceptible ``S`` are infected at the force of infection
``biting_rate * mosquito_to_human * Iv * (1 - infection_protection) + imported``, of which a share ``mobility``
is instead the force of infection at nearby facilities (people travel and are bitten there; weighted by
``exp(-distance / mobility_range_km)``), so epidemics spread between neighbours. They pass the liver stage ``ES``
and then become clinical with probability ``clinical_probability_naive`` or asymptomatic ``A``. Clinical cases
seek care with probability ``treatment_seeking`` and are treated ``T``; the rest stay clinical and untreated
``C`` before becoming asymptomatic. Treated and asymptomatic infections clear to ``R``, who have clinical
immunity: when infected again (through ``ER``) they become clinical only with probability
``clinical_probability_immune``. Immunity wanes back to ``S``. People are born susceptible and die at a constant
rate. Infectiousness to mosquitoes differs by state (``infectiousness_*``).

Outputs per period: ``incidence``, the clinical cases that come to the facility for treatment (the cases a
facility can report); ``clinical_incidence``, all clinical cases; ``prevalence``, the share infected at the end
of the period; and ``eir``, infectious bites per person in the period.

Before the first period the model runs ``burn_in_years`` of the first year's climate without interventions,
so it starts near its seasonal equilibrium. A continued simulation starts from the checkpoint's state instead.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..context import Context
from ..priors import Params

NAME = "dynamics"
INPUTS = (
    "biting_rate",
    "egg_rate",
    "larval_survival",
    "larval_development_rate",
    "parasite_development_rate",
    "vector_competence",
    "mosquito_mortality",
    "habitat",
    "biting_multiplier",
    "mosquito_mortality_multiplier",
    "infection_protection",
)
OUTPUTS = ("incidence", "clinical_incidence", "prevalence", "eir")
COMPARTMENTS = ("L", "Sv", "E1", "E2", "E3", "Iv", "S", "ES", "ER", "C", "T", "A", "R")
EIP_STAGES = 3


def _leave(x, rate, h):
    """Amount leaving a compartment with total exit rate ``rate`` over ``h`` days."""
    return x * (1 - jnp.exp(-rate * h))


def _split(x, rates: dict, h) -> dict:
    """Split what leaves ``x`` over ``h`` days between competing exits in proportion to their rates."""
    total = sum(rates.values())
    out = _leave(x, total, h)
    return {name: out * rate / jnp.maximum(total, 1e-12) for name, rate in rates.items()}


def _neighbours(distances, range_km):
    """Where a facility's travellers go: other facilities weighted by ``exp(-distance / range_km)``, rows summing
    to one (to itself when it has no neighbours)."""
    distances = jnp.asarray(distances)
    n = len(distances)
    weight = jnp.exp(-distances / range_km) * (1 - jnp.eye(n))
    total = weight.sum(axis=1, keepdims=True)
    return jnp.where(total > 1e-12, weight / jnp.maximum(total, 1e-12), jnp.eye(n))


def step(s: dict, x: dict, k: dict, h) -> tuple[dict, dict]:
    """Advance the state by ``h`` days; ``x`` holds this period's inputs and ``k`` the facility constants."""
    bite = x["biting_rate"] * x["biting_multiplier"]
    mu_v = x["mosquito_mortality"] * x["mosquito_mortality_multiplier"]
    infectious = k["inf_c"] * s["C"] + k["inf_t"] * s["T"] + k["inf_a"] * s["A"]
    lam_v = bite * x["vector_competence"] * infectious
    local = bite * k["b"] * s["Iv"] * (1 - x["infection_protection"])
    lam_h = (1 - k["mobility"]) * local + k["mobility"] * (k["neighbours"] @ local) + k["imported"]

    # Larvae: eggs in; development and density-dependent death out (exact for constant inflow over the step).
    survival = jnp.clip(x["larval_survival"], 1e-3, 1.0)
    develop = x["larval_development_rate"]
    capacity = jnp.maximum(x["capacity"], 1e-9)
    adults = s["Sv"] + s["E1"] + s["E2"] + s["E3"] + s["Iv"]
    eggs = x["egg_rate"] * adults
    rate_l = develop + develop * (1 - survival) / survival * (1 + s["L"] / capacity) + 1e-9
    keep_l = jnp.exp(-rate_l * h)
    larvae = s["L"] * keep_l + eggs * (1 - keep_l) / rate_l
    emerged = 0.5 * develop * 0.5 * (s["L"] + larvae) * h

    # Adult mosquitoes.
    progress = EIP_STAGES * x["parasite_development_rate"]
    sv = _split(s["Sv"], {"infected": lam_v, "die": mu_v}, h)
    e1 = _split(s["E1"], {"on": progress, "die": mu_v}, h)
    e2 = _split(s["E2"], {"on": progress, "die": mu_v}, h)
    e3 = _split(s["E3"], {"on": progress, "die": mu_v}, h)
    iv_out = _leave(s["Iv"], mu_v, h)

    # People.
    mu_h = k["death"]
    sh = _split(s["S"], {"infected": lam_h, "die": mu_h}, h)
    es = _split(s["ES"], {"on": k["liver"], "die": mu_h}, h)
    er = _split(s["ER"], {"on": k["liver"], "die": mu_h}, h)
    c = _split(s["C"], {"on": k["recover_c"], "die": mu_h}, h)
    t = _split(s["T"], {"on": k["recover_t"], "die": mu_h}, h)
    a = _split(s["A"], {"on": k["recover_a"], "die": mu_h}, h)
    r = _split(s["R"], {"wane": k["waning"], "infected": lam_h, "die": mu_h}, h)
    clinical = es["on"] * k["clinical_naive"] + er["on"] * k["clinical_immune"]
    treated = clinical * k["treatment"]
    untreated = clinical - treated
    asymptomatic = es["on"] + er["on"] - clinical
    deaths = sh["die"] + es["die"] + er["die"] + c["die"] + t["die"] + a["die"] + r["die"]

    new = {
        "L": larvae,
        "Sv": s["Sv"] - sv["infected"] - sv["die"] + emerged,
        "E1": s["E1"] - e1["on"] - e1["die"] + sv["infected"],
        "E2": s["E2"] - e2["on"] - e2["die"] + e1["on"],
        "E3": s["E3"] - e3["on"] - e3["die"] + e2["on"],
        "Iv": s["Iv"] - iv_out + e3["on"],
        "S": s["S"] - sh["infected"] - sh["die"] + r["wane"] + deaths,
        "ES": s["ES"] - es["on"] - es["die"] + sh["infected"],
        "ER": s["ER"] - er["on"] - er["die"] + r["infected"],
        "C": s["C"] - c["on"] - c["die"] + untreated,
        "T": s["T"] - t["on"] - t["die"] + treated,
        "A": s["A"] - a["on"] - a["die"] + asymptomatic + c["on"],
        "R": s["R"] - r["wane"] - r["infected"] - r["die"] + t["on"] + a["on"],
    }
    flows = {"treated": treated, "clinical": clinical, "bites": bite * s["Iv"] * h}
    return new, flows


def simulate_periods(state: dict, xs: dict, k: dict, steps: int) -> tuple[dict, dict]:
    """Run the model over periods; ``xs`` holds per-period inputs with periods first."""

    def period(s, x):
        h = x["days"] / steps

        def body(_, carry):
            s, acc = carry
            s, flows = step(s, x, k, h)
            return s, {name: acc[name] + flows[name] for name in acc}

        zeros = jnp.zeros_like(s["S"])
        s, acc = jax.lax.fori_loop(0, steps, body, (s, {"treated": zeros, "clinical": zeros, "bites": zeros}))
        return s, {**acc, "prevalence": s["C"] + s["T"] + s["A"]}

    return jax.lax.scan(period, state, xs)


def initial_state(capacity) -> dict:
    zeros = jnp.zeros_like(capacity)
    return {**{name: zeros for name in COMPARTMENTS}, "L": 0.5 * capacity, "Sv": 0.1 * capacity, "S": zeros + 0.95,
            "A": zeros + 0.05}


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    n, m = ctx.n_facilities, ctx.n_periods
    k = {
        "b": p.per_facility("mosquito_to_human"),
        "liver": 1 / p.per_facility("liver_stage_days"),
        "clinical_naive": p.per_facility("clinical_probability_naive"),
        "clinical_immune": p.per_facility("clinical_probability_immune"),
        "treatment": p.per_facility("treatment_seeking"),
        "recover_c": 1 / p.per_facility("untreated_clinical_days"),
        "recover_t": 1 / p.per_facility("treated_days"),
        "recover_a": 1 / p.per_facility("asymptomatic_days"),
        "waning": 1 / (365.25 * p.per_facility("immunity_years")),
        "inf_c": p.per_facility("infectiousness_clinical"),
        "inf_t": p.per_facility("infectiousness_treated"),
        "inf_a": p.per_facility("infectiousness_asymptomatic"),
        "imported": p.per_facility("imported_per_1000_per_year") / 1000 / 365.25,
        "death": 1 / (365.25 * p.per_facility("life_expectancy_years")),
        "mobility": p.per_facility("mobility"),
        "neighbours": _neighbours(ctx.distances(), p("mobility_range_km")),
    }
    capacity = p.per_facility("larval_capacity")

    # Autocorrelated noise on the larval habitat: weather and water management that the covariates miss.
    ar = p("habitat_noise_ar") ** (1 / ctx.per_month)
    noise_sd = p("habitat_noise_sd")
    innovations = numpyro.sample("habitat_noise_innovations", dist.Normal(0, 1).expand([m, n]))
    # A share of the innovations is common to all facilities (weather anomalies span a region), so the noise
    # does not average away when facilities are summed to districts.
    common = numpyro.sample("habitat_noise_common", dist.Normal(0, 1).expand([m]))
    shared = p("habitat_noise_shared")
    innovations = jnp.sqrt(shared) * common[:, None] + jnp.sqrt(1 - shared) * innovations
    previous = state["noise"] if state else jnp.zeros(n)

    def ar_step(prev, z):
        value = ar * prev + noise_sd * jnp.sqrt(1 - ar**2) * z
        return value, value

    last_noise, noise = jax.lax.scan(ar_step, previous, innovations)

    def per_period(name):
        return jnp.broadcast_to(jnp.asarray(inputs[name], dtype=float), (n, m)).T

    xs = {name: per_period(name) for name in INPUTS if name != "habitat"}
    # Slow change in larval habitat (development, drainage, land use, vector control not modelled otherwise).
    elapsed_years = jnp.asarray(ctx.elapsed_periods) / ctx.per_year
    trend = jnp.exp(elapsed_years[:, None] * p.per_facility("habitat_trend")[None, :])
    xs["capacity"] = capacity[None, :] * per_period("habitat") * jnp.exp(noise) * trend
    xs["days"] = jnp.asarray(ctx.days)

    steps = ctx.steps_per_period
    if state:
        start = {name: state[name] for name in COMPARTMENTS}
    else:
        year = ctx.first_year
        burn_in = {name: jnp.tile(value[:year], (int(p("burn_in_years")),) + (1,) * (value.ndim - 1)) for name, value in xs.items()}
        burn_in["capacity"] = capacity[None, :] * jnp.tile(per_period("habitat")[:year], (int(p("burn_in_years")), 1))
        for name, neutral in (("biting_multiplier", 1.0), ("mosquito_mortality_multiplier", 1.0), ("infection_protection", 0.0)):
            burn_in[name] = jnp.full_like(burn_in[name], neutral)
        start, _ = simulate_periods(initial_state(capacity), burn_in, k, steps)

    final, out = simulate_periods(start, xs, k, steps)
    population = jnp.asarray(ctx.data["population"])
    outputs = {
        "incidence": out["treated"].T * population,
        "clinical_incidence": out["clinical"].T * population,
        "prevalence": out["prevalence"].T,
        "eir": out["bites"].T,
    }
    return outputs, {**final, "noise": last_noise}
