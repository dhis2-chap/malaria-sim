"""Space: facility locations and spatially correlated variation between facilities.

Any parameter can vary between facilities with a spatially smooth part (see ``priors.Params``). This module
owns how that smooth part is made. Today it is a Gaussian process with a squared-exponential kernel over the
facilities' great-circle distances, drawn exactly by a Cholesky factor (fine up to a few thousand facilities), or, for locations on a regular grid
(``Grid``), by FFTs over its squares. A CAR model over an adjacency graph, or another kernel, would go here.
"""

import json
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

EARTH_RADIUS_KM = 6371.0


def facility_coordinates(polygons_file: str) -> dict[str, tuple[float, float]]:
    """Centroid (lat, lon) of each facility's polygon, keyed by location id."""
    with open(polygons_file) as f:
        features = json.load(f)["features"]
    coords = {}
    for feature in features:
        ring = np.array(feature["geometry"]["coordinates"][0])
        coords[str(feature["id"])] = (float(ring[:, 1].mean()), float(ring[:, 0].mean()))
    return coords


def distance_km(coords: np.ndarray) -> np.ndarray:
    """Great-circle distances between (lat, lon) rows."""
    lat, lon = np.radians(coords[:, 0])[:, None], np.radians(coords[:, 1])[:, None]
    a = np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def spatial_normal(distances: np.ndarray, range_km, white_noise):
    """Turn independent standard normals at the facilities into a smooth unit-variance spatial field."""
    kernel = jnp.exp(-0.5 * (jnp.asarray(distances) / range_km) ** 2) + 1e-4 * jnp.eye(len(distances))  # 1e-6 fails in float32 for many close facilities
    return jnp.linalg.cholesky(kernel) @ white_noise


@dataclass(frozen=True)
class Grid:
    """Locations that are pieces of the squares of a regular grid, for many locations (thousands of cells).

    ``square`` gives each location's square as (row, column) in a grid of ``shape``; several locations may share a
    square. ``km`` is a square's size (north-south, east-west) in km. On a grid, the spatially smooth variation
    and the travel between locations are computed on the squares with FFTs (``field``, ``spreader``), so neither
    needs the dense distance matrix between locations, whose size grows with their number squared.
    """

    square: np.ndarray
    shape: tuple[int, int]
    km: tuple[float, float]

    @property
    def padded(self) -> tuple[int, int]:
        """The grid doubled in both directions, so that FFT convolutions do not wrap around."""
        return 2 * self.shape[0], 2 * self.shape[1]

    @property
    def n_white(self) -> int:
        """Number of standard normals ``field`` takes."""
        return self.padded[0] * self.padded[1]

    def _offsets_km(self):
        """Distance in km of each square of the padded grid from square (0, 0), with offsets wrapped."""
        rows, cols = self.padded
        dy = np.minimum(np.arange(rows), rows - np.arange(rows)) * self.km[0]
        dx = np.minimum(np.arange(cols), cols - np.arange(cols)) * self.km[1]
        return np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)

    def _at_locations(self, values):
        return values[self.square[:, 0], self.square[:, 1]]

    def field(self, range_km, white_noise):
        """A smooth unit-variance field at the locations, squared-exponential with length scale ``range_km``
        between squares (as ``spatial_normal``), from ``n_white`` standard normals by circulant embedding."""
        kernel = jnp.exp(-0.5 * (jnp.asarray(self._offsets_km()) / range_km) ** 2)
        eigen = jnp.sqrt(jnp.maximum(jnp.fft.fft2(kernel).real, 0.0))
        white = jnp.reshape(white_noise, self.padded)
        return self._at_locations(jnp.fft.ifft2(eigen * jnp.fft.fft2(white)).real)

    def gravity(self, range_km, weight):
        """A function that takes a value per location and returns, per location, the mean of it over all
        locations weighted by ``weight`` (people, typically) times ``exp(-distance / range_km)`` between
        squares: where a traveller from here ends up, if they go where the people are but less often the
        further it is. ``range_km`` of 0 or less drops the distance term, which is the whole country pooled by
        population, and the location's own square counts, unlike in ``spreader``."""
        rows, cols = self.padded
        index = self.square[:, 0] * cols + self.square[:, 1]
        weight = jnp.asarray(weight)
        mass = jnp.zeros(rows * cols).at[index].add(weight).reshape(rows, cols)
        if range_km is None or range_km <= 0:
            total = jnp.sum(weight)

            def pool(values):
                return jnp.sum(weight * values) / jnp.maximum(total, 1e-9)

            return pool

        kernel_fft = jnp.fft.rfft2(jnp.exp(-jnp.asarray(self._offsets_km()) / range_km))
        reachable = self._at_locations(jnp.fft.irfft2(jnp.fft.rfft2(mass) * kernel_fft, s=(rows, cols)))

        def spread(values):
            # Both sums are over squares, so one convolution each: the people-weighted value, and the people.
            carried = jnp.zeros(rows * cols).at[index].add(weight * values).reshape(rows, cols)
            reached = self._at_locations(jnp.fft.irfft2(jnp.fft.rfft2(carried) * kernel_fft, s=(rows, cols)))
            return jnp.where(reachable > 1e-9, reached / jnp.maximum(reachable, 1e-9), values)

        return spread

    def spreader(self, range_km):
        """A function that takes a value per location and returns, per location, the mean over the other
        occupied squares of the squares' mean values, weighted by ``exp(-distance / range_km)`` (as
        ``dynamics._neighbours``; a location's own square is left out). A location with no other occupied
        square gets its own value."""
        rows, cols = self.padded
        kernel = jnp.exp(-jnp.asarray(self._offsets_km()) / range_km).at[0, 0].set(0.0)
        kernel_fft = jnp.fft.rfft2(kernel)
        index = self.square[:, 0] * cols + self.square[:, 1]
        count = np.zeros(rows * cols)
        np.add.at(count, index, 1.0)
        occupied = (count > 0).astype(float).reshape(rows, cols)
        total = jnp.fft.irfft2(jnp.fft.rfft2(occupied) * kernel_fft, s=(rows, cols))
        total = self._at_locations(total)
        count = jnp.asarray(np.maximum(count, 1.0))

        def spread(values):
            mean = (jnp.zeros(rows * cols).at[index].add(values) / count).reshape(rows, cols)
            weighted = self._at_locations(jnp.fft.irfft2(jnp.fft.rfft2(mean) * kernel_fft, s=(rows, cols)))
            return jnp.where(total > 1e-9, weighted / jnp.maximum(total, 1e-9), values)

        return spread
