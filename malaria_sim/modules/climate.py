"""Climate: temperature and rainfall to the entomological parameters of the transmission model.

Climate acts on transmission only through these parameters; ``dynamics`` takes them as given.

Temperature sets the mosquito and parasite traits through thermal performance curves, the approach of
Mordecai et al. (2013, Ecology Letters 16:22-30): a Briere curve ``c T (T - Tmin) sqrt(Tmax - T)`` for rates
that rise and then drop sharply, and a quadratic ``c (T - Tmin) (Tmax - T)`` for symmetric ones, both zero
outside (Tmin, Tmax):

- ``biting_rate`` (bites per mosquito per day), Briere;
- ``egg_rate`` (eggs per female per day), quadratic;
- ``larval_survival`` (probability an egg becomes an adult), quadratic;
- ``larval_development_rate`` (1 / days from egg to adult), Briere;
- ``parasite_development_rate`` (1 / extrinsic incubation days), Briere;
- ``vector_competence`` (probability a bite on an infectious person infects the mosquito), quadratic;
- ``mosquito_mortality`` (per day), from daily adult survival ``q2 T^2 + q1 T + q0`` (Martens 1997).

``heat_tolerance`` (C) shifts every curve to the right, keeping its shape: the mosquitoes experience the mean
air temperature minus that much. It is tolerance of heat, so it applies in full only on days well above
``indoor_reference_temperature`` and fades out below it (a logistic in the air temperature, 2 C wide). The fits are for *Anopheles gambiae* in the laboratory, while *An. arabiensis*,
the main vector of the Sahel, tolerates more heat (Lyons et al. 2014, Parasit Vectors 7:19), and larvae in
water and adults resting indoors or in shade are cooler than the air on hot days.

``indoor_buffering`` (0 to 1) moves the temperature the mosquitoes experience towards
``indoor_reference_temperature`` by that share, before the shift: resting adults spend most of their time in
houses, which are warmer than the air in cool highlands and cooler in the heat (Paaijmans & Thomas 2011,
Malaria Journal 10:183, measured 2 to 3 C above the outdoor mean in huts of the Kenyan highlands). Without it
the laboratory curves leave almost no transmission at the 18 to 21 C of the East African highlands, where
malaria is common. 0 leaves the air temperature as it is.

``heat_buffering`` (0 to 1) is further buffering on days above the reference only, as a share of what
``indoor_buffering`` leaves: it flattens the hot side of every curve without moving the cold threshold.

Adult survival is the one trait read at the air temperature by default. ``adult_survival_felt`` (0 to 1) reads
it by that share at the experienced temperature instead; at 1 heat tolerance and houses protect the adults
too, and transmission no longer falls off above about 28 C the way the laboratory curves have it.

Where the data has ``temperature_range`` (the day's maximum minus its minimum, C), two more parameters say
what of the day's course the mosquitoes experience. ``night_lean`` (-1 to 1) moves the temperature they
experience from the day's mean towards its minimum by that share of half the range (biting and resting adults
are active and exposed at night; negative leans to the afternoon, as larvae in sunlit pools). ``daily_swing``
(0 to 1) is the share of the day's swing that reaches them: every curve is then averaged over four points of
a sine course around the experienced mean instead of read at the mean. The curves bend, so a swing around a
cool mean speeds development up and around a warm mean slows it (Paaijmans et al. 2009), and where the mean is
under a curve's lower limit the afternoon still counts. Both are 0 by default, which is the daily mean alone.

The default curve parameters in ``priors/climate.yaml`` are the published fits (Mordecai et al. 2013, Table 2).
They are for constant temperatures in the laboratory: daily swings speed parasite development below about 21 C
and slow it above (Paaijmans et al. 2009), houses are about 3 C warmer than the air outside in the highlands
(Paaijmans & Thomas 2011), and *An. arabiensis* stands clearly more heat than *An. gambiae* s.s. (Kirby &
Lindsay 2004; Lyons et al. 2012), which is what the buffering and tolerance parameters are for.

Rainfall fills a pool of standing water that drains with time constant ``water_memory_days``; the larval
habitat is a permanent part plus a part that saturates with the pool: ``pool**s / (pool**s + half**s)`` with
``s`` the ``habitat_steepness``. At 1 any rain gives habitat in proportion; above 1 light rain gives almost none
and the habitat comes on once the pool nears ``habitat_half_saturation_mm``, as where pools form only after the
ground is wet, so that of two rainy seasons the lighter one may count for little. The steep form is scaled so
that each place's mean habitat over the simulated period is what plain saturation gives: the steepness moves
habitat from dry to wet times and does not change its amount (at its peak the relative habitat may then pass 1). A share ``slow_water_share`` of that
rain-fed part follows instead a slow pool, with time constant ``slow_water_memory_days``: flood plains, river
margins and irrigated fields that stay wet for weeks or months after the rain, beside puddles that dry in days.
The two memories, the saturation, the permanent part and the slow share may each differ between places (a
``facility`` field in the priors), which gives places seasons of different length and sharpness under the
same rain. Adult mosquitoes die faster in dry air, which the temperature curves do not know (they were measured
at high humidity): the death rate is multiplied by ``1 + dry_air_mortality * dryness``, where dryness is
``exp(-rain / dry_air_rain_mm)`` of the recent rain in mm a day (the fast pool over its memory), standing in for
humidity: 1 with no rain, near 0 from a few millimetres a day. With it the season ends when the rain does. Where
the data has ``relative_humidity`` (a share, 0 to 1), a part ``dry_air_from_humidity`` of the dryness is read from
it instead: ``sigmoid((dry_air_humidity - humidity) / dry_air_humidity_width)``, a half at ``dry_air_humidity``
(survival of Anopheles falls off below about half saturation: Bayoh 2001; Yamana and Eltahir 2013). The part is
a parameter because humid air without rain (coasts, lake shores, the weeks after the rains) and rain in dry air
differ in which of the two says more. Heavy rain also flushes larvae out of
their habitat (Paaijmans et al. 2007; Kakamega and Uganda studies): in a period whose rain exceeds
``flushing_threshold_mm`` a month, the habitat is divided by ``1 + flushing * (rain / threshold - 1)``.
``habitat`` is relative (0-1); ``dynamics`` scales it by each facility's carrying capacity.
"""

import jax
import jax.numpy as jnp

from ..context import Context
from ..priors import Params

NAME = "climate"
INPUTS: tuple[str, ...] = ()
OUTPUTS = (
    "biting_rate",
    "egg_rate",
    "larval_survival",
    "larval_development_rate",
    "parasite_development_rate",
    "vector_competence",
    "mosquito_mortality",
    "habitat",
)


COURSE = (-0.9239, -0.3827, 0.3827, 0.9239)  # cos of four evenly spaced times of a sine day


def briere(t, c, t_min, t_max):
    inside = (t > t_min) & (t < t_max)
    return jnp.where(inside, c * t * (t - t_min) * jnp.sqrt(jnp.clip(t_max - t, 0, None)), 0.0)


def quadratic(t, c, t_min, t_max):
    inside = (t > t_min) & (t < t_max)
    return jnp.where(inside, c * (t - t_min) * (t_max - t), 0.0)


def water_pool(rain_per_day, days, memory_days, initial):
    """Exponential filter of daily rainfall over periods: the water stored, in mm, at the end of each period."""

    def step(water, x):
        rain, d = x
        keep = jnp.exp(-d / memory_days)
        water = water * keep + rain * memory_days * (1 - keep)
        return water, water

    last, pool = jax.lax.scan(step, initial, (rain_per_day.T, jnp.broadcast_to(days[:, None], rain_per_day.T.shape)))
    return pool.T, last


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    t = jnp.asarray(ctx.data["mean_temperature"])
    if "lift_m" in ctx.data:  # people's houses stand higher or lower than the ground the temperature is for
        t = t - p("lapse_rate") * jnp.asarray(ctx.data["lift_m"])[:, :1] / 1000.0
    swing = 0.0
    if "temperature_range" in ctx.data:  # the day's course: lean to the night, and how much of the swing is felt
        half_range = jnp.asarray(ctx.data["temperature_range"]) / 2.0
        t = t - p("night_lean") * half_range
        swing = p("daily_swing") * half_range

    reference = p("indoor_reference_temperature")
    # Above the reference the buffering may be stronger (``heat_buffering``): shade, houses and water keep
    # mosquitoes out of the heat of the day more than anything warms them in the cold.
    buffering = p("indoor_buffering")
    buffering = jnp.where(t > reference, buffering + (1 - buffering) * p("heat_buffering"), buffering)
    felt = t + buffering * (reference - t) - p("heat_tolerance") * jax.nn.sigmoid((t - reference) / 2.0)

    def over_day(f, mean):
        """``f`` averaged over a sine course of the day around ``mean`` (four points of equal weight)."""
        return sum(f(mean + swing * c) for c in COURSE) / len(COURSE)

    def curve(kind, trait):
        return over_day(lambda at: kind(at, p(f"{trait}_c"), p(f"{trait}_tmin"), p(f"{trait}_tmax")), felt)

    # Adult survival is read at the air temperature, or by a share ``adult_survival_felt`` at the temperature
    # the mosquitoes experience (houses, shade and heat tolerance): resting adults are not in the open air.
    lived = t + p("adult_survival_felt") * (felt - t)
    survival = over_day(lambda at: jnp.clip(p("adult_survival_q2") * at**2 + p("adult_survival_q1") * at + p("adult_survival_q0"), 0.01, 0.99), lived)

    days = jnp.asarray(ctx.days)
    rain_per_day = jnp.asarray(ctx.data["rainfall"]) / days[None, :]
    # What shapes the season may differ between places (puddles on sand, flood plains, irrigated fields), so each
    # is read per place; given as one value it is the same everywhere.
    half = p.per_facility("habitat_half_saturation_mm")[:, None]

    def filled(memory, key):
        initial = state[key] if state and key in state else rain_per_day[:, : ctx.first_year].mean(axis=1) * memory
        pool, last = water_pool(rain_per_day, days, memory, initial)
        # ``habitat_steepness`` 1 is plain saturation; above 1 little water gives almost no habitat and the
        # habitat comes on around ``half`` (pools that form only once the ground is wet).
        water = jnp.maximum(pool, 0.0)
        risen = water ** steep
        sharp = risen / (risen + half ** steep)
        # The steepness moves habitat between wet and dry times and leaves each place's mean over the period
        # as plain saturation has it, so it changes the shape of the season and not the amount of malaria.
        plain = water / (water + half)
        sharp = sharp * plain.mean(axis=1, keepdims=True) / jnp.maximum(sharp.mean(axis=1, keepdims=True), 1e-9)
        return sharp, last, pool

    steep = p("habitat_steepness")
    memory = p.per_facility("water_memory_days")
    fast, last, fast_pool = filled(memory, "water")
    recent_rain = fast_pool / memory[:, None]  # the fast pool in mm, over its memory: mm a day
    dryness = jnp.exp(-recent_rain / p("dry_air_rain_mm"))
    if "relative_humidity" in ctx.data:
        humidity = jnp.asarray(ctx.data["relative_humidity"])
        dry_air = jax.nn.sigmoid((p("dry_air_humidity") - humidity) / p("dry_air_humidity_width"))
        part = p("dry_air_from_humidity")
        dryness = (1 - part) * dryness + part * dry_air
    slow_share = p.per_facility("slow_water_share")[:, None]
    slow, last_slow, _ = filled(p.per_facility("slow_water_memory_days"), "slow_water")
    permanent = p.per_facility("permanent_habitat")[:, None]
    if "water_share" in ctx.data:
        # Mapped water (lake shores, wetland, flooded fields) is habitat that does not wait for rain: where
        # the location has it, a share ``water_habitat`` of the rain-fed habitat becomes permanent, which
        # raises the level and flattens the season. A location counts as at water by 1 - exp(-share / reach):
        # with ``water_reach_share`` 0.05, two thirds at 5% of its land and nearly all at 15%.
        at_water = 1 - jnp.exp(-jnp.clip(jnp.asarray(ctx.data["water_share"])[:, :1], 0.0, 1.0) / p("water_reach_share"))
        permanent = permanent + (1 - permanent) * p("water_habitat") * at_water
    habitat = permanent + (1 - permanent) * ((1 - slow_share) * fast + slow_share * slow)
    excess = jnp.maximum(rain_per_day * 30.4 / p("flushing_threshold_mm") - 1, 0)
    habitat = habitat / (1 + p("flushing") * excess)

    outputs = {
        "biting_rate": curve(briere, "biting"),
        "egg_rate": curve(quadratic, "egg"),
        "larval_survival": jnp.clip(curve(quadratic, "larval_survival"), 0, 1),
        "larval_development_rate": curve(briere, "larval_development"),
        "parasite_development_rate": curve(briere, "parasite_development"),
        "vector_competence": jnp.clip(curve(quadratic, "vector_competence"), 0, 1),
        # Dry air kills adults: with no recent rain the death rate is 1 + dry_air_mortality times higher.
        "mosquito_mortality": -jnp.log(survival) * (1 + p("dry_air_mortality") * dryness),
        "habitat": habitat,
    }
    return outputs, {"water": last, "slow_water": last_slow}
