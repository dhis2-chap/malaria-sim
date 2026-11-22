"""Health system and reporting: which treated cases are recorded, and which periods are missing.

- A share ``confirmation_rate`` of the cases treated at the facility is tested and recorded (varies between
  facilities), growing by ``reporting_trend`` on the log scale a year (for example wider testing).
- Test-kit stockouts start with ``stockout_rate`` per month, last 1-3 months, and cut recorded cases to
  ``stockout_factor``.
- Each facility reports a share ``completeness`` of periods at random (varies between facilities), has reporting
  outages of 1 to ``outage_max_months`` months starting with ``outage_rate`` per month, and a share
  ``late_start_fraction`` of facilities start reporting up to ``late_start_max_months`` after the start.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..context import Context
from ..priors import WORLD, Params

NAME = "reporting"
INPUTS = ("incidence",)
OUTPUTS = ("expected_reported", "is_reported")


def _episodes(starts, lengths, remaining):
    """Whether an episode (stockout, outage) is under way in each period, given per-period starts and lengths."""

    def step(left, x):
        start, length = x
        left = jnp.where(start, jnp.maximum(left, length), left)
        return jnp.maximum(left - 1, 0), left > 0

    remaining, active = jax.lax.scan(step, remaining, (starts.T, lengths.T))
    return active.T, remaining


def run(ctx: Context, p: Params, inputs: dict, state: dict | None) -> tuple[dict, dict]:
    n, m = ctx.n_facilities, ctx.n_periods
    per_month = ctx.per_month
    elapsed_years = jnp.asarray(ctx.elapsed_periods) / ctx.per_year
    state = state or {"stockout_left": jnp.zeros(n, dtype=int), "outage_left": jnp.zeros(n, dtype=int)}

    stock_starts = numpyro.sample("stockout_starts", dist.Bernoulli(p("stockout_rate") / per_month).expand([n, m]))
    stock_months = numpyro.sample("stockout_months", dist.DiscreteUniform(1, 3).expand([n, m]))
    stocked_out, stock_left = _episodes(stock_starts.astype(bool), jnp.round(stock_months * per_month).astype(int),
                                        state["stockout_left"])

    outage_starts = numpyro.sample("outage_starts", dist.Bernoulli(p("outage_rate") / per_month).expand([n, m]))
    outage_months = numpyro.sample("outage_months", dist.DiscreteUniform(1, int(p("outage_max_months"))).expand([n, m]))
    in_outage, outage_left = _episodes(outage_starts.astype(bool), jnp.round(outage_months * per_month).astype(int),
                                       state["outage_left"])

    with numpyro.plate("facilities", n):
        late = numpyro.sample("late_start", dist.Bernoulli(p("late_start_fraction")), infer=WORLD)
        start_month = numpyro.sample("late_start_month", dist.DiscreteUniform(1, int(p("late_start_max_months"))), infer=WORLD)
    opens_at = jnp.where(late.astype(bool), jnp.round(start_month * per_month), 0)
    is_open = jnp.asarray(ctx.elapsed_periods)[None, :] >= opens_at[:, None]

    missed = numpyro.sample("missed", dist.Bernoulli(1 - jnp.broadcast_to(p("completeness"), (n, m))))
    is_reported = is_open & ~in_outage & ~missed.astype(bool)

    recorded = p("confirmation_rate") * jnp.exp(p("reporting_trend") * elapsed_years)[None, :]
    expected = inputs["incidence"] * recorded * jnp.where(stocked_out, p("stockout_factor"), 1.0)
    return {"expected_reported": expected, "is_reported": is_reported}, {"stockout_left": stock_left, "outage_left": outage_left}
