"""Prior specifications, turned into NumPyro sample sites.

Priors are written per module in YAML (``malaria_sim/priors/<module>.yaml``). A parameter's spec is one of:

- a plain value: fixed, e.g. ``dispersion: 5.0``;
- a distribution: ``{dist: lognormal, median: 5.0, sigma: 0.5}``; see ``DISTRIBUTIONS`` for the names and
  their arguments;
- a value that varies between facilities:
  ``{value: <spec>, facility: {sd: <spec>, scale: log, spatial_fraction: <spec>, range_km: <spec>}}``.
  Each facility gets ``value`` shifted on the given scale (``log``, ``logit`` or ``identity``) by a normal
  deviation with standard deviation ``sd``, of which the share ``spatial_fraction`` of the variance is a
  spatially smooth field with length scale ``range_km`` (see ``space.py``).

Any number inside a spec can itself be a spec, so hyperpriors nest.

Every site drawn here is marked as part of the **world** (``infer={"world": True}``): the parameter values,
including each facility's own values, that stay fixed when a simulation is continued from a checkpoint.
Per-period randomness drawn inside the modules is not.
"""

from typing import Any

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import expit, logit

from .context import Context

WORLD = {"world": True}

DISTRIBUTIONS = {
    "normal": (("loc", "scale"), lambda loc, scale: dist.Normal(loc, scale)),
    "lognormal": (("median", "sigma"), lambda median, sigma: dist.LogNormal(jnp.log(median), sigma)),
    "halfnormal": (("scale",), lambda scale: dist.HalfNormal(scale)),
    "uniform": (("low", "high"), lambda low, high: dist.Uniform(low, high)),
    "randint": (("low", "high"), lambda low, high: dist.DiscreteUniform(low, high)),
    "beta": (("mean", "concentration"), lambda mean, concentration: dist.Beta(mean * concentration, (1 - mean) * concentration)),
    # a normal kept between two bounds: for a fitted prior that must stay inside the range of the one it came from
    "truncnormal": (("loc", "scale", "low", "high"), lambda loc, scale, low, high: dist.TruncatedNormal(loc, scale, low=low, high=high)),
}

SCALES = {
    "identity": (lambda x: x, lambda x: x),
    "log": (jnp.log, jnp.exp),
    "logit": (logit, expit),
}
FACILITY_FIELDS = {"sd", "scale", "spatial_fraction", "range_km"}


def is_varying(spec: Any) -> bool:
    return isinstance(spec, dict) and set(spec) == {"value", "facility"}


def sample_spec(spec: Any, name: str) -> Any:
    """Sample a spec that does not vary between facilities; plain values are returned as they are."""
    if isinstance(spec, list):
        return [sample_spec(item, f"{name}.{i}") for i, item in enumerate(spec)]
    if not isinstance(spec, dict):
        return spec
    if "dist" not in spec:
        raise ValueError(f"{name}: a spec must be a value, have 'dist', or have 'value' and 'facility'; got {spec}")
    kind = spec["dist"]
    if kind == "choice":
        if set(spec) != {"dist", "values"} or not spec["values"]:
            raise ValueError(f"{name}: choice takes a non-empty list of values")
        values = jnp.asarray(spec["values"])
        index = numpyro.sample(name, dist.Categorical(probs=jnp.ones(len(values)) / len(values)), infer=WORLD)
        return values[index]
    if kind not in DISTRIBUTIONS:
        raise ValueError(f"{name}: unknown distribution {kind!r}; use one of {sorted(DISTRIBUTIONS) + ['choice']}")
    arg_names, make = DISTRIBUTIONS[kind]
    given = set(spec) - {"dist"}
    if given != set(arg_names):
        raise ValueError(f"{name}: {kind} takes {', '.join(arg_names)}; got {', '.join(sorted(given))}")
    args = {key: sample_spec(spec[key], f"{name}.{key}") for key in arg_names}
    return numpyro.sample(name, make(**args), infer=WORLD)


class Params:
    """One module's parameters, sampled on first use.

    ``params("name")`` is a scalar, or a column of shape (facilities, 1) for a parameter that varies between
    facilities, so it broadcasts against (facilities, periods) arrays. ``params.per_facility("name")`` is always
    a vector of shape (facilities,).
    """

    def __init__(self, module: str, specs: dict[str, Any], ctx: Context):
        self.module = module
        self._specs = specs
        self._ctx = ctx
        self._cache: dict[str, Any] = {}

    def __call__(self, name: str) -> Any:
        if name not in self._cache:
            if name not in self._specs:
                raise KeyError(f"{self.module} has no prior for {name!r}; add it to priors/{self.module}.yaml")
            spec = self._specs[name]
            self._cache[name] = self._varying(name, spec) if is_varying(spec) else sample_spec(spec, name)
        return self._cache[name]

    def per_facility(self, name: str):
        return jnp.broadcast_to(jnp.asarray(self(name), dtype=float).reshape(-1, 1), (self._ctx.n_facilities, 1))[:, 0]

    def _varying(self, name: str, spec: dict):
        facility = spec["facility"]
        unknown = set(facility) - FACILITY_FIELDS
        if unknown:
            raise ValueError(f"{name}: unknown facility fields {sorted(unknown)}; use {sorted(FACILITY_FIELDS)}")
        scale = facility.get("scale", "log")
        if scale not in SCALES:
            raise ValueError(f"{name}: unknown scale {scale!r}; use one of {sorted(SCALES)}")
        value = sample_spec(spec["value"], f"{name}.value")
        sd = sample_spec(facility.get("sd", 0.0), f"{name}.sd")
        spatial_fraction = sample_spec(facility.get("spatial_fraction", 0.0), f"{name}.spatial_fraction")
        n = self._ctx.n_facilities
        with numpyro.plate(f"{name}.facilities", n):
            own = numpyro.sample(f"{name}.own", dist.Normal(0, 1), infer=WORLD)
        deviation = jnp.sqrt(1 - spatial_fraction) * own
        if not (isinstance(spatial_fraction, (int, float)) and spatial_fraction == 0):
            range_km = sample_spec(facility.get("range_km", 75.0), f"{name}.range_km")
            with numpyro.plate(f"{name}.facilities_spatial", self._ctx.n_spatial_white):
                white = numpyro.sample(f"{name}.spatial", dist.Normal(0, 1), infer=WORLD)
            deviation = deviation + jnp.sqrt(spatial_fraction) * self._ctx.spatial_field(range_km, white)
        to_scale, from_scale = SCALES[scale]
        return from_scale(to_scale(value) + sd * deviation)[:, None]
