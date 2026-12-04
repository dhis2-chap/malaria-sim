"""Calibration by simulation: approximate Bayesian computation (ABC) on summary statistics.

The reporting module has discrete events (outages, closures, stockouts), so its likelihood cannot be written
down for gradient-based inference. Instead, parameters are drawn from ranges, datasets are simulated, and the
parameters whose summary statistics come closest to the observed ones are kept. This is done in rounds
(sequential Monte Carlo): each round proposes around the parameters kept so far and keeps the closest share
again, with importance weights that correct for proposing near the earlier particles.

A range is ``{low, high, scale}`` with scale ``linear``, ``log`` or ``logit``; the prior is uniform on that
scale. The parameter name is the simulator's (names are unique across modules); ``<name>.sd`` is the standard
deviation between facilities of a parameter that varies between them.
"""

from collections.abc import Callable
from copy import deepcopy

import numpy as np

TRANSFORMS = {
    "linear": (lambda x: x, lambda x: x),
    "log": (np.log, np.exp),
    "logit": (lambda x: np.log(x / (1 - x)), lambda x: 1 / (1 + np.exp(-x))),
}
WHOLE_NUMBERS = ("outage_max_months", "late_start_max_months", "disruption_max_months")


def from_unit(u: np.ndarray, ranges: dict) -> dict[str, float]:
    """Parameter values for a point in the unit cube."""
    values = {}
    for x, (name, spec) in zip(u, ranges.items()):
        forward, back = TRANSFORMS[spec.get("scale", "linear")]
        value = float(back(forward(spec["low"]) + x * (forward(spec["high"]) - forward(spec["low"]))))
        values[name] = float(round(value)) if name in WHOLE_NUMBERS else value
    return values


def with_values(priors: dict, values: dict[str, float]) -> dict:
    """The priors with parameters set: ``name`` sets the value, ``name.sd`` the spread between facilities."""
    priors = deepcopy(priors)
    owner = {name: module for module, params in priors.items() for name in params}
    for key, value in values.items():
        name, _, field = key.partition(".")
        if name not in owner:
            raise ValueError(f"unknown parameter {name!r}")
        params = priors[owner[name]]
        varying = isinstance(params[name], dict) and "facility" in params[name]
        if field == "sd":
            if not varying:
                raise ValueError(f"{name} does not vary between facilities, so it has no sd")
            params[name]["facility"]["sd"] = value
        elif field:
            raise ValueError(f"unknown field {field!r} in {key!r}; only 'sd'")
        elif varying:
            params[name]["value"] = value
        else:
            params[name] = value
    return priors


def as_overrides(priors: dict, values: dict[str, float]) -> dict:
    """The changed specs as ``{module: {parameter: spec}}``, the format of a priors file."""
    changed = with_values(priors, values)
    names = {key.partition(".")[0] for key in values}
    return {module: {name: spec for name, spec in params.items() if name in names}
            for module, params in changed.items() if names & set(params)}


def distances(stats: np.ndarray, observed: np.ndarray, scale: np.ndarray, cap: float = 10.0) -> np.ndarray:
    """Root mean square of the scaled differences over the statistics the observed data has; a statistic a
    simulation could not compute counts as ``cap``."""
    known = np.isfinite(observed)
    z = np.abs(stats[..., known] - observed[known]) / scale[known]
    z = np.where(np.isfinite(z), np.minimum(z, cap), cap)
    return np.sqrt((z**2).mean(axis=-1))


def robust_scale(stats: np.ndarray) -> np.ndarray:
    """Spread of each statistic over simulations: median absolute deviation, as a standard deviation."""
    median = np.nanmedian(stats, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(stats - median), axis=0)
    return np.where(np.isfinite(mad) & (mad > 0), mad, 1.0)


def abc_smc(simulate: Callable[[np.ndarray, int], np.ndarray], observed: np.ndarray, n_parameters: int,
            n_particles: int, n_rounds: int, keep: float = 0.25, seed: int = 0,
            report: Callable[[int, float, int, int], None] | None = None, max_batches: int = 4) -> dict:
    """Sequential ABC in the unit cube with a uniform prior.

    ``simulate(points, first_seed)`` returns the summary statistics of one simulation per row of ``points``.
    The first round simulates ``n_particles`` points and keeps the closest share ``keep``. Every later round
    halves the accepted region: its threshold is the median distance of the points kept so far, and it simulates
    batches of ``n_particles`` proposals around them until as many are within the threshold as the first round
    kept, or ``max_batches`` are done. It stops early when a round accepts too few to go on. Returns the kept
    points with their weights, statistics and distances, and the scale of the statistics.
    """
    rng = np.random.default_rng(seed)
    n_keep = max(int(keep * n_particles), n_parameters + 2)
    points = rng.uniform(size=(n_particles, n_parameters))
    stats = simulate(points, seed)
    n_simulated = n_particles
    scale = robust_scale(stats)
    distance = distances(stats, observed, scale)
    closest = np.argsort(distance)[:n_keep]
    kept, kept_stats, kept_distance = points[closest], stats[closest], distance[closest]
    weights = np.full(len(kept), 1 / len(kept))
    if report:
        report(0, float(kept_distance.max()), len(kept), n_simulated)
    for round_ in range(1, n_rounds):
        threshold = float(np.median(kept_distance))
        # Proposals: a kept point plus normal noise with twice the weighted covariance of the kept points.
        covariance = 2 * np.atleast_2d(np.cov(kept.T, aweights=weights)) + 1e-10 * np.eye(n_parameters)
        factor = np.linalg.cholesky(covariance)
        accepted: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(max_batches):
            proposals = np.empty((0, n_parameters))
            while len(proposals) < n_particles:
                centre = kept[rng.choice(len(kept), size=n_particles, p=weights)]
                proposal = centre + rng.normal(size=centre.shape) @ factor.T
                proposals = np.vstack([proposals, proposal[((proposal >= 0) & (proposal <= 1)).all(axis=1)]])
            proposals = proposals[:n_particles]
            stats = simulate(proposals, seed + n_simulated)
            n_simulated += n_particles
            distance = distances(stats, observed, scale)
            inside = distance < threshold
            accepted.append((proposals[inside], stats[inside], distance[inside]))
            if sum(len(a[0]) for a in accepted) >= n_keep:
                break
        new, new_stats, new_distance = (np.concatenate(parts) for parts in zip(*accepted))
        if len(new) < n_parameters + 2:
            if report:
                report(round_, threshold, len(new), n_simulated)
            break
        # Weights: the uniform prior over the density the proposals were drawn from.
        diff = np.linalg.solve(factor, (new[:, None, :] - kept[None, :, :]).reshape(-1, n_parameters).T)
        squared = (diff**2).sum(axis=0).reshape(len(new), len(kept))
        new_weights = 1 / np.maximum((weights[None, :] * np.exp(-0.5 * squared)).sum(axis=1), 1e-300)
        kept, kept_stats, kept_distance, weights = new, new_stats, new_distance, new_weights / new_weights.sum()
        if report:
            report(round_, threshold, len(kept), n_simulated)
    return {"points": kept, "weights": weights, "stats": kept_stats, "distance": kept_distance, "scale": scale,
            "n_simulated": n_simulated}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][min(np.searchsorted(cumulative, q), len(values) - 1)])
