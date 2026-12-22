"""Prevalence restated between age ranges, after Smith et al. (2007).

The simulator has no age structure, so its prevalence is all-age, while surveys examine children (under five in
DHS and MIS, 2 to 10 in the Malaria Atlas Project's maps). ``convert_prevalence`` is the standardisation of
Smith, D. L. et al., Standardizing estimates of the Plasmodium falciparum parasite rate, Malar J 6, 131 (2007),
transcribed from the ``malariaAtlas`` R package (``convertPrevalence.R``, by Nick Golding and Dave Smith). It
describes prevalence as seen by microscopy; it knows nothing of rapid tests, which read higher.
"""

import numpy as np

PF_SMITH_2007 = (1.807675, 0.446326, 0.070376, 9.422033)  # b, s, c, alpha
# The proportion of the population in each year of age, 0 to 84, as used in that paper: single years to 30, then
# five-year bands.
SAMPLE_WEIGHTS = np.array(
    [0.03916203, 0.04464933, 0.0464907, 0.04703639, 0.04468962, 0.04430289, 0.04088593, 0.04048751,
     0.0385978, 0.03586601, 0.03665516, 0.02850493, 0.03038655, 0.02493861, 0.02169105, 0.01506840,
     0.01481482, 0.01519726, 0.01474023, 0.01553814, 0.01193805, 0.01220409, 0.01202119, 0.01202534,
     0.01283806, 0.01083728, 0.01095784, 0.01092874, 0.01067932, 0.01137331]
    + [0.01035001] * 5 + [0.008342426] * 5 + [0.00660059] * 5 + [0.004597861] * 5
    + [0.003960774] * 5 + [0.003045687] * 5 + [0.002761077] * 5 + [0.001275367] * 20
)


def _observed(age: np.ndarray, p_prime: np.ndarray, params=PF_SMITH_2007) -> np.ndarray:
    """Prevalence seen at each age: true prevalence times the test's sensitivity at that age."""
    b, s, c, alpha = params
    true = p_prime[:, None] * (1 - np.exp(-b * age[None, :]))
    sensitivity = 1 - s * (1 - np.minimum(1.0, np.exp(-c * (age - alpha))))
    return true * sensitivity[None, :]


def _over_ages(p_prime: np.ndarray, age_min: int, age_max: int) -> np.ndarray:
    """``_observed`` averaged over an age range, weighted by how many people are that old."""
    age = np.arange(age_min, age_max) + 0.5
    weights = SAMPLE_WEIGHTS[np.ceil(age).astype(int) - 1]
    return (_observed(age, p_prime) * weights).sum(axis=1) / weights.sum()


def convert_prevalence(prevalence, age_in=(0, 85), age_out=(2, 10)) -> np.ndarray:
    """Restate a prevalence measured over one age range as the prevalence over another.

    Both ranges are half-open whole years, so "2 to 10" is ``(2, 10)`` and under five is ``(0, 5)``. The model is
    inverted by interpolation on a fine grid of the equilibrium prevalence rather than root-finding per value,
    which keeps it vectorised.
    """
    values = np.asarray(prevalence, dtype=float)
    p_prime = np.linspace(0.0, 1.0, 4001)
    at_in, at_out = _over_ages(p_prime, *age_in), _over_ages(p_prime, *age_out)
    fitted = np.interp(values.ravel(), at_in, p_prime)  # at_in rises with p_prime, so this inverts it
    return np.where(np.isfinite(values), np.interp(fitted, p_prime, at_out).reshape(values.shape), np.nan)


_GRID = np.linspace(0.0, 1.0, 2001)
_UNDER_FIVE = convert_prevalence(_GRID, age_out=(0, 5))


def under_five(prevalence):
    """An all-age prevalence restated for children under five, on JAX arrays (a lookup in ``convert_prevalence``)."""
    import jax.numpy as jnp

    return jnp.interp(prevalence, jnp.asarray(_GRID), jnp.asarray(_UNDER_FIVE))
