"""Dengue climate: temperature and rainfall to the traits of *Aedes aegypti* and the dengue virus.

Temperature sets each trait through the thermal performance curves of Mordecai et al. (2017, PLoS Negl Trop Dis
11:e0005568, "Detecting the impact of temperature on transmission of Zika, dengue, and chikungunya using
mechanistic models"), fitted to laboratory data on *Ae. aegypti*: a Briere curve ``c T (T - T0) sqrt(Tm - T)``
or a quadratic ``c (T - T0) (Tm - T)``, zero outside (T0, Tm):

- ``biting_rate`` (bites per mosquito per day), Briere;
- ``egg_rate`` (eggs per female per day), Briere;
- ``larval_survival`` (probability an egg becomes an adult), quadratic;
- ``larval_development_rate`` (1 / days from egg to adult), Briere;
- ``mosquito_mortality`` (per day): 1 / adult lifespan, quadratic in days;
- ``virus_development_rate`` (1 / extrinsic incubation days), Briere;
- ``mosquito_to_human`` (b, the chance an infectious bite infects a person), Briere;
- ``human_to_mosquito`` (c, the chance a bite on an infectious person infects the mosquito), Briere.

Together they give a transmission potential that peaks near 29 C and vanishes below about 18 C and above about
34 C, as in the paper. Mosquitoes rest indoors and near people, so the simulator may see the measured air
temperature plus an offset (set by the caller, as for malaria).

*Ae. aegypti* breeds in containers: water storage jars, tyres, discarded containers. Part of the habitat is
permanent (stored water, ``permanent_habitat``); the rest fills with rain, through a pool of standing water that
drains with time constant ``water_memory_days`` and saturates at ``habitat_half_saturation_mm``, and very heavy
rain flushes containers (``flushing`` above ``flushing_threshold_mm`` a month). ``habitat`` is relative (0-1);
``dynamics`` scales it by each location's carrying capacity.

Adults also die faster in the dry season: low humidity shortens *Aedes* survival (Brady et al. 2013, Parasit
Vectors 6:351), which the laboratory lifespan curve leaves out. Mortality is multiplied by
``1 + dry_season_mortality * (1 - wetness)``, where wetness is the rain-filled share of the water pool's
saturation (0 when dry, near 1 when wet). 0 (the default) turns it off.
"""

import jax.numpy as jnp

from ..context import Context
from ..modules.climate import briere, quadratic, water_pool
from ..priors import Params

NAME = "climate"
INPUTS: tuple[str, ...] = ()
OUTPUTS = (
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
TRAITS = {
    "biting_rate": (briere, "biting"),
    "egg_rate": (briere, "egg"),
    "larval_survival": (quadratic, "larval_survival"),
    "larval_development_rate": (briere, "larval_development"),
    "virus_development_rate": (briere, "virus_development"),
    "mosquito_to_human": (briere, "mosquito_to_human"),
    "human_to_mosquito": (briere, "human_to_mosquito"),
}


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    t = jnp.asarray(ctx.data["mean_temperature"])

    def curve(kind, trait):
        return kind(t, p(f"{trait}_c"), p(f"{trait}_tmin"), p(f"{trait}_tmax"))

    outputs = {name: curve(kind, trait) for name, (kind, trait) in TRAITS.items()}
    for name in ("larval_survival", "mosquito_to_human", "human_to_mosquito"):
        outputs[name] = jnp.clip(outputs[name], 0, 1)
    lifespan = curve(quadratic, "lifespan")
    outputs["mosquito_mortality"] = 1 / jnp.clip(lifespan, 1.0, None)

    days = jnp.asarray(ctx.days)
    rain_per_day = jnp.asarray(ctx.data["rainfall"]) / days[None, :]
    memory = p("water_memory_days")
    initial = state["water"] if state else rain_per_day[:, : ctx.first_year].mean(axis=1) * memory
    pool, last = water_pool(rain_per_day, days, memory, initial)
    permanent = p("permanent_habitat")
    wetness = pool / (pool + p("habitat_half_saturation_mm"))
    habitat = permanent + (1 - permanent) * wetness
    excess = jnp.maximum(rain_per_day * 30.4 / p("flushing_threshold_mm") - 1, 0)
    outputs["habitat"] = habitat / (1 + p("flushing") * excess)
    outputs["mosquito_mortality"] = outputs["mosquito_mortality"] * (1 + p("dry_season_mortality") * (1 - wetness))
    return outputs, {"water": last}
