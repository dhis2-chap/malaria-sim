"""Health system and reporting: which treated cases are recorded, and which periods are missing.

- A share ``confirmation_rate`` of the cases treated at the facility is tested and recorded (varies between
  facilities), growing by ``reporting_trend`` on the log scale a year (for example wider testing).
- Test-kit stockouts start with ``stockout_rate`` per month, last 1-3 months, and cut recorded cases to
  ``stockout_factor``.
- Recording also drifts: autocorrelated noise on the log of the recorded share (``recording_noise_sd``,
  month-to-month autocorrelation ``recording_noise_ar``, a share ``recording_noise_shared`` of it common to all
  facilities), and level shifts that persist (``level_shift_rate`` per facility month, log size sd
  ``level_shift_sd``), as when what is counted changes or a district gains facilities.
- Service disruptions hit all facilities at once (``disruption_rate`` per month, lasting 1 to
  ``disruption_max_months`` months), cutting attendance to ``disruption_factor``, as COVID-19 did in 2020.
- Each facility reports a share ``completeness`` of periods at random (varies between facilities), has reporting
  outages of 1 to ``outage_max_months`` months starting with ``outage_rate`` per month, and a share
  ``late_start_fraction`` of facilities start reporting up to ``late_start_max_months`` after the start.
- Facilities close, or leave the reporting system, for good with ``closure_rate`` per month.
- Reporting also fails for many facilities of a parent at once (a holiday week, a system outage in the
  district): in a parent-period that starts with ``shared_gap_rate`` per month, each of its facilities misses
  the period with probability ``shared_gap_share``.

``steady_reported`` is the expected count with complete and steady reporting: the treated cases times the
facility's confirmation rate and its trend, with no stockouts, drift, level shifts, disruptions, missed periods,
outages, late starts or closures. It is the curve under the reporting artefacts.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from ..context import Context
from ..priors import WORLD, Params

NAME = "reporting"
INPUTS = ("incidence",)
OUTPUTS = ("expected_reported", "is_reported", "steady_reported")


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
    steady = inputs["incidence"] * recorded  # what a facility would report with none of the problems below

    # Drift in recording: AR(1) noise on the log scale, partly common to all facilities.
    ar = p("recording_noise_ar") ** (1 / per_month)
    shared = p("recording_noise_shared")
    own = numpyro.sample("recording_noise_own", dist.Normal(0, 1).expand([m, n]))
    common = numpyro.sample("recording_noise_common", dist.Normal(0, 1).expand([m]))
    innovations = jnp.sqrt(shared) * common[:, None] + jnp.sqrt(1 - shared) * own
    previous = state.get("recording_noise", jnp.zeros(n))
    noise_sd = p("recording_noise_sd")  # sampled here, not inside the scan

    def ar_step(prev, z):
        value = ar * prev + noise_sd * jnp.sqrt(1 - ar**2) * z
        return value, value

    last_noise, drift = jax.lax.scan(ar_step, previous, innovations)
    # Level shifts: steps on the log scale that persist.
    shift_starts = numpyro.sample("level_shift_starts", dist.Bernoulli(p("level_shift_rate") / per_month).expand([n, m]))
    shift_sizes = numpyro.sample("level_shift_sizes", dist.Normal(0, 1).expand([n, m]))
    shifts = state.get("level_shift", jnp.zeros(n))[:, None] + jnp.cumsum(
        shift_starts * shift_sizes * p("level_shift_sd"), axis=1)
    # Service disruptions, common to all facilities.
    disruption_starts = numpyro.sample("disruption_starts", dist.Bernoulli(p("disruption_rate") / per_month).expand([1, m]))
    disruption_months = numpyro.sample("disruption_months", dist.DiscreteUniform(1, int(p("disruption_max_months"))).expand([1, m]))
    disrupted, disruption_left = _episodes(disruption_starts.astype(bool),
                                           jnp.round(disruption_months * per_month).astype(int),
                                           state.get("disruption_left", jnp.zeros(1, dtype=int)))

    recorded = recorded * jnp.exp(drift.T + shifts) * jnp.where(disrupted, p("disruption_factor"), 1.0)
    expected = inputs["incidence"] * recorded * jnp.where(stocked_out, p("stockout_factor"), 1.0)
    # Closures: from the period a facility closes it never reports again.
    closures = numpyro.sample("closure_starts", dist.Bernoulli(p("closure_rate") / per_month).expand([n, m]))
    closed = state.get("closed", jnp.zeros(n, dtype=bool))[:, None] | (jnp.cumsum(closures, axis=1) > 0)
    # Gaps shared by the facilities of a parent: sampled last, so that a rate of zero leaves all else as it was.
    parent, n_parents = ctx.parent_index
    gap_periods = numpyro.sample("shared_gap_periods", dist.Bernoulli(p("shared_gap_rate") / per_month).expand([n_parents, m]))
    gap_hits = numpyro.sample("shared_gap_hits", dist.Bernoulli(jnp.broadcast_to(p("shared_gap_share"), (n, m))))
    is_reported = is_reported & ~(gap_periods.astype(bool)[parent] & gap_hits.astype(bool))
    new_state = {"stockout_left": stock_left, "outage_left": outage_left, "recording_noise": last_noise,
                 "level_shift": shifts[:, -1], "disruption_left": disruption_left, "closed": closed[:, -1]}
    return {"expected_reported": expected, "is_reported": is_reported & ~closed, "steady_reported": steady}, new_state
