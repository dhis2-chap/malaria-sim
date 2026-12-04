"""Dengue dynamics: four serotypes in people, transmitted by *Aedes aegypti*.

Climate enters only through the traits from ``dengue.climate``. The model runs in steps of about a day, with the
inputs held constant within each period. Compartments are fractions of the location's population (mosquitoes
and larvae per person), with a serotype axis of length 4 where it applies.

**Mosquitoes.** As in the malaria simulator: larvae ``L`` hatch from eggs of all adult females, develop at
``larval_development_rate`` and die at a rate set by ``larval_survival`` and crowding ``(1 + L / K)``, where the
carrying capacity ``K`` is the location's ``larval_capacity`` times the container ``habitat``, with
autocorrelated noise and a slow trend. Half the emerging adults are female. Adult females are susceptible
``Sv``, incubating one serotype in three stages ``Ev1-Ev3`` (each a third of 1 / ``virus_development_rate``, so
the extrinsic incubation period is peaked) or infectious ``Iv``, and die at ``mosquito_mortality``. They are
infected at ``biting_rate * human_to_mosquito`` times the infectiousness of people with each serotype.

**People** (the structure of Wearing & Rohani 2006, PNAS 103:11802, and Reich et al. 2013, J R Soc Interface
10:20130414). Everyone starts naive ``S0``. A first infection with serotype ``i`` (``E1 -> I1``) is followed by
temporary protection against all serotypes ``C`` (mean ``cross_protection_years``), then by susceptibility
``S1`` to the three other serotypes only. A second infection (``E2 -> I2``) leaves lifelong protection against
all (``R``): third and fourth infections are rare and mostly mild, so they are left out. Infections are
symptomatic with probability ``symptomatic_primary`` (first) or ``symptomatic_secondary`` (second; antibody
enhancement makes second infections more often severe); only symptomatic cases can be reported.
``secondary_infectiousness`` scales how infectious second infections are to mosquitoes. People die at a constant
rate (``life_expectancy_years``) and are born naive, which is what replenishes the susceptibles between epidemics.

The force of infection on people from serotype ``i`` is ``biting_rate * mosquito_to_human * Iv_i``, of which a
share ``mobility`` is that at nearby locations (weighted by ``exp(-distance / mobility_range_km)``), plus
imported infections, ``imported_per_million_per_year`` per serotype, multiplied each period by lognormal noise
partly common to all locations (``import_noise_sd``, ``import_noise_ar``, ``import_noise_shared``): serotypes
are reintroduced from elsewhere, and the timing of those sparks shifts the multi-year cycles.

Outputs per period: ``incidence``, symptomatic cases (the cases that can be reported); ``infections``, all
infections; ``naive_share``, the share never infected at the end of the period; and ``seroprevalence``, the share
ever infected.

Before the first period the model runs ``burn_in_years`` of the first year's climate, so it starts near its
endemic state with the serotype mix that state has. A continued simulation starts from the checkpoint's state.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..context import Context
from ..modules.dynamics import _neighbours
from ..priors import Params

NAME = "dynamics"
INPUTS = (
    "biting_rate",
    "egg_rate",
    "larval_survival",
    "larval_development_rate",
    "mosquito_mortality",
    "virus_development_rate",
    "mosquito_to_human",
    "human_to_mosquito",
    "habitat",
)
OUTPUTS = ("incidence", "infections", "naive_share", "seroprevalence")
SEROTYPES = 4
EIP_STAGES = 3
SCALAR = ("L", "Sv", "S0", "R")
PER_SEROTYPE = ("Ev1", "Ev2", "Ev3", "Iv", "E1", "I1", "C", "S1", "E2", "I2")
COMPARTMENTS = SCALAR + PER_SEROTYPE


def _out(x, rate, h):
    """Amount leaving a compartment with total exit rate ``rate`` over ``h`` days."""
    return x * -jnp.expm1(-rate * h)


def step(s: dict, x: dict, k: dict, h) -> tuple[dict, dict]:
    """Advance the state by ``h`` days; ``x`` holds this period's inputs and ``k`` the location constants."""
    col = lambda v: v[:, None]  # noqa: E731 - (n,) to (n, 1), against the serotype axis
    bite = x["biting_rate"]
    mu_v = x["mosquito_mortality"]
    infectious = s["I1"] + k["phi"][:, None] * s["I2"]
    lam_v = col(bite * x["human_to_mosquito"]) * infectious  # (n, 4)
    local = col(bite * x["mosquito_to_human"]) * s["Iv"]
    mob = col(k["mobility"])
    lam = (1 - mob) * local + mob * (k["neighbours"] @ local) + col(k["imported"]) * x["imports"]
    big = lam.sum(1)

    # Larvae, as in the malaria simulator.
    survival = jnp.clip(x["larval_survival"], 1e-3, 1.0)
    develop = x["larval_development_rate"]
    capacity = jnp.maximum(x["capacity"], 1e-9)
    adults = s["Sv"] + (s["Ev1"] + s["Ev2"] + s["Ev3"] + s["Iv"]).sum(1)
    eggs = x["egg_rate"] * adults
    rate_l = develop + develop * (1 - survival) / survival * (1 + s["L"] / capacity) + 1e-9
    keep_l = jnp.exp(-rate_l * h)
    larvae = s["L"] * keep_l + eggs * (1 - keep_l) / rate_l
    emerged = 0.5 * develop * 0.5 * (s["L"] + larvae) * h

    # Mosquitoes.
    total_v = lam_v.sum(1) + mu_v
    sv_out = _out(s["Sv"], total_v, h)
    sv_infected = col(sv_out / jnp.maximum(total_v, 1e-12)) * lam_v
    progress = col(EIP_STAGES * x["virus_development_rate"])
    mu = col(mu_v)

    def stage(name):
        out = _out(s[name], progress + mu, h)
        return out * progress / jnp.maximum(progress + mu, 1e-12), out

    on1, out1 = stage("Ev1")
    on2, out2 = stage("Ev2")
    on3, out3 = stage("Ev3")
    iv_out = _out(s["Iv"], mu, h)

    # People.
    mu_h = k["death"]
    s0_total = big + mu_h
    s0_out = _out(s["S0"], s0_total, h)
    primary = col(s0_out / s0_total) * lam
    incubation, recovery, waning = col(k["incubation"]), col(k["recovery"]), col(k["waning"])
    m_h = col(mu_h)

    def flow(name, rate):
        out = _out(s[name], rate + m_h, h)
        return out * rate / (rate + m_h), out

    e1_on, e1_out = flow("E1", incubation)
    i1_on, i1_out = flow("I1", recovery)
    c_on, c_out = flow("C", waning)
    # Second infections: those protected against serotype i are infected by the other three.
    s1_rate = col(big) - lam + m_h
    s1_out = _out(s["S1"], s1_rate, h)
    w = s1_out / s1_rate
    secondary = lam * (w.sum(1, keepdims=True) - w)
    e2_on, e2_out = flow("E2", incubation)
    i2_on, i2_out = flow("I2", recovery)
    r_out = _out(s["R"], mu_h, h)
    # Deaths: what left each compartment other than by its onward flow (from S1: those not infected).
    deaths = (s0_out - primary.sum(1) + r_out
              + (e1_out - e1_on + i1_out - i1_on + c_out - c_on + e2_out - e2_on + i2_out - i2_on).sum(1)
              + (s1_out - w * (col(big) - lam)).sum(1))

    new = {
        "L": larvae,
        "Sv": s["Sv"] - sv_out + emerged,
        "Ev1": s["Ev1"] - out1 + sv_infected,
        "Ev2": s["Ev2"] - out2 + on1,
        "Ev3": s["Ev3"] - out3 + on2,
        "Iv": s["Iv"] - iv_out + on3,
        "S0": s["S0"] - s0_out + deaths,
        "E1": s["E1"] - e1_out + primary,
        "I1": s["I1"] - i1_out + e1_on,
        "C": s["C"] - c_out + i1_on,
        "S1": s["S1"] - s1_out + c_on,
        "E2": s["E2"] - e2_out + secondary,
        "I2": s["I2"] - i2_out + e2_on,
        "R": s["R"] - r_out + i2_on.sum(1),
    }
    flows = {
        "symptomatic": k["p1"] * e1_on.sum(1) + k["p2"] * e2_on.sum(1),
        "infections": e1_on.sum(1) + e2_on.sum(1),
    }
    return new, flows


def simulate_periods(state: dict, xs: dict, k: dict, steps: int) -> tuple[dict, dict]:
    """Run the model over periods; ``xs`` holds per-period inputs with periods first."""

    def period(s, x):
        h = x["days"] / steps

        def body(_, carry):
            s, acc = carry
            s, flows = step(s, x, k, h)
            return s, {name: acc[name] + flows[name] for name in acc}

        zeros = jnp.zeros_like(s["S0"])
        s, acc = jax.lax.fori_loop(0, steps, body, (s, {"symptomatic": zeros, "infections": zeros}))
        return s, {**acc, "naive": s["S0"]}

    return jax.lax.scan(period, state, xs)


def initial_state(capacity) -> dict:
    n = capacity.shape[0]
    zeros = jnp.zeros((n, SEROTYPES))
    state = {name: zeros for name in PER_SEROTYPE}
    state["S1"] = zeros + 0.05
    state["I1"] = zeros + 1e-5
    return {**state, "L": 0.5 * capacity, "Sv": 0.1 * capacity, "S0": jnp.full(n, 0.4) - 4e-5, "R": jnp.full(n, 0.4)}


def _ar_noise(name: str, m: int, n: int, sd, ar, shared, previous):
    """AR(1) noise (periods, locations, ...) with a share ``shared`` of its innovations common to all locations."""
    own = numpyro.sample(f"{name}_innovations", dist.Normal(0, 1).expand([m, *previous.shape]))
    common = numpyro.sample(f"{name}_common", dist.Normal(0, 1).expand([m, 1, *previous.shape[1:]]))
    innovations = jnp.sqrt(shared) * common + jnp.sqrt(1 - shared) * own

    def ar_step(prev, z):
        value = ar * prev + sd * jnp.sqrt(1 - ar**2) * z
        return value, value

    return jax.lax.scan(ar_step, previous, innovations)


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    n, m = ctx.n_facilities, ctx.n_periods
    k = {
        "incubation": 1 / p.per_facility("intrinsic_incubation_days"),
        "recovery": 1 / p.per_facility("infectious_days"),
        "waning": 1 / (365.25 * p.per_facility("cross_protection_years")),
        "p1": p.per_facility("symptomatic_primary"),
        "p2": p.per_facility("symptomatic_secondary"),
        "phi": p.per_facility("secondary_infectiousness"),
        "imported": p.per_facility("imported_per_million_per_year") / 1e6 / 365.25,
        "death": 1 / (365.25 * p.per_facility("life_expectancy_years")),
        "mobility": p.per_facility("mobility"),
        "neighbours": _neighbours(ctx.distances(), p("mobility_range_km")),
    }
    capacity = p.per_facility("larval_capacity")
    per_month = ctx.per_month

    last_habitat, habitat_noise = _ar_noise(
        "habitat_noise", m, n, p("habitat_noise_sd"), p("habitat_noise_ar") ** (1 / per_month),
        p("habitat_noise_shared"), state["habitat_noise"] if state else jnp.zeros(n))
    last_imports, import_noise = _ar_noise(
        "import_noise", m, n, p("import_noise_sd"), p("import_noise_ar") ** (1 / per_month),
        p("import_noise_shared"), state["import_noise"] if state else jnp.zeros((n, SEROTYPES)))

    def per_period(name):
        return jnp.broadcast_to(jnp.asarray(inputs[name], dtype=float), (n, m)).T

    xs = {name: per_period(name) for name in INPUTS if name != "habitat"}
    elapsed_years = jnp.asarray(ctx.elapsed_periods) / ctx.per_year
    trend = jnp.exp(elapsed_years[:, None] * p.per_facility("habitat_trend")[None, :])
    xs["capacity"] = capacity[None, :] * per_period("habitat") * jnp.exp(habitat_noise) * trend
    sd = p("import_noise_sd")
    xs["imports"] = jnp.exp(import_noise - sd**2 / 2)  # mean 1
    xs["days"] = jnp.asarray(ctx.days)

    steps = ctx.steps_per_period
    if state:
        start = {name: state[name] for name in COMPARTMENTS}
    else:
        year = ctx.first_year
        reps = int(p("burn_in_years"))
        burn_in = {name: value[:year] for name, value in xs.items()}
        burn_in["capacity"] = capacity[None, :] * per_period("habitat")[:year]
        burn_in["imports"] = jnp.ones_like(burn_in["imports"])
        start = jax.lax.fori_loop(0, reps, lambda _, s: simulate_periods(s, burn_in, k, steps)[0],
                                  initial_state(capacity))

    final, out = simulate_periods(start, xs, k, steps)
    population = jnp.asarray(ctx.data["population"])
    outputs = {
        "incidence": out["symptomatic"].T * population,
        "infections": out["infections"].T * population,
        "naive_share": out["naive"].T,
        "seroprevalence": 1 - out["naive"].T,
    }
    return outputs, {**final, "habitat_noise": last_habitat, "import_noise": last_imports}
