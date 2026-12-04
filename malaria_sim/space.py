"""Space: facility locations and spatially correlated variation between facilities.

Any parameter can vary between facilities with a spatially smooth part (see ``priors.Params``). This module
owns how that smooth part is made. Today it is a Gaussian process with a squared-exponential kernel over the
facilities' great-circle distances, drawn exactly by a Cholesky factor (fine up to a few thousand facilities).
A CAR model over an adjacency graph, or another kernel, would go here.
"""

import json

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
