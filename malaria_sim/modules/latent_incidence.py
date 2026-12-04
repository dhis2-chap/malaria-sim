"""Latent incidence: treated cases without climate or transmission, to calibrate reporting on its own.

Stands in for ``climate``, ``interventions`` and ``dynamics`` (see ``LATENT_PIPELINE``). Facilities with the same
parent (district) share weather, so they share the shape of their case curve over time. A facility's expected
treated cases are its own level times its parent's curve:

- the level is ``baseline_cases`` a year (varies between facilities), times a parent effect with log sd
  ``parent_level_sd``;
- the curve is a season, ``season_amplitude`` times a cosine on the log scale peaking at ``season_peak_month``
  (1.0 is the start of January; both vary between parents with sd ``season_amplitude_parent_sd`` and
  ``season_peak_parent_sd``), plus autocorrelated anomalies on the log scale (``incidence_anomaly_sd``,
  month-to-month autocorrelation ``incidence_anomaly_ar``, a share ``incidence_anomaly_shared`` of it common to
  all parents). Both are scaled to average one, so the level is the yearly mean.

If the dataset has a column ``incidence_shape``, it is used as the curve instead (for example the smoothed
observed parent totals, see ``summary.parent_shape``), scaled to average one for each facility.

Whatever all facilities of a parent have in common ends up in the curve, so reporting changes that hit a whole
parent or the whole country cannot be told from incidence here. What differs between the facilities of a parent
is left for ``reporting`` to explain. Without parents in the context, all facilities share one curve.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import i0

from ..context import Context
from ..priors import WORLD, Params

NAME = "latent_incidence"
INPUTS: tuple[str, ...] = ()
OUTPUTS = ("incidence",)


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    m = ctx.n_periods
    parent, n_parents = ctx.parent_index
    with numpyro.plate("parents", n_parents):
        parent_level = numpyro.sample("parent_level", dist.Normal(0, 1), infer=WORLD)
    level = p.per_facility("baseline_cases") / ctx.per_year * jnp.exp(p("parent_level_sd") * parent_level[parent])

    if "incidence_shape" in ctx.data:
        shape = jnp.asarray(ctx.data["incidence_shape"])
        curve = shape / jnp.maximum(shape.mean(axis=1, keepdims=True), 1e-12)
        return {"incidence": level[:, None] * curve}, {"anomaly": (state or {}).get("anomaly", jnp.zeros(n_parents))}

    with numpyro.plate("parents_season", n_parents):
        amplitude_dev = numpyro.sample("season_amplitude_parent", dist.Normal(0, 1), infer=WORLD)
        peak_dev = numpyro.sample("season_peak_parent", dist.Normal(0, 1), infer=WORLD)
    amplitude = p("season_amplitude") * jnp.exp(p("season_amplitude_parent_sd") * amplitude_dev)
    peak = (p("season_peak_month") + p("season_peak_parent_sd") * peak_dev - 1) / 12
    year_fraction = jnp.asarray(ctx.decimal_years % 1)
    season = amplitude[:, None] * jnp.cos(2 * jnp.pi * (year_fraction[None, :] - peak[:, None]))
    season = season - jnp.log(i0(amplitude))[:, None]  # exp(season) averages one over the year

    ar = p("incidence_anomaly_ar") ** (1 / ctx.per_month)
    shared = p("incidence_anomaly_shared")
    own = numpyro.sample("anomaly_own", dist.Normal(0, 1).expand([m, n_parents]))
    common = numpyro.sample("anomaly_common", dist.Normal(0, 1).expand([m]))
    innovations = jnp.sqrt(shared) * common[:, None] + jnp.sqrt(1 - shared) * own
    anomaly_sd = p("incidence_anomaly_sd")
    if state:
        previous = state["anomaly"]
    else:  # start from the stationary distribution, not from zero
        previous = anomaly_sd * numpyro.sample("anomaly_start", dist.Normal(0, 1).expand([n_parents]))

    def ar_step(prev, z):
        value = ar * prev + anomaly_sd * jnp.sqrt(1 - ar**2) * z
        return value, value

    last, anomaly = jax.lax.scan(ar_step, previous, innovations)
    curve = jnp.exp(season + anomaly.T - anomaly_sd**2 / 2)
    return {"incidence": level[:, None] * curve[parent]}, {"anomaly": last}
