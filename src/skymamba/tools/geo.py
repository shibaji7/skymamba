# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Great circles on the spherical Earth of the package (radius `skymamba.constants.RE_KM`).

Angles are in degrees, distances in km along the ground, azimuths clockwise from north. Arguments broadcast. Positions are handled as unit
vectors, so short distances, antipodes and poles need no special formula. At a pole "north" follows from the longitude given, and between
antipodes the azimuth is not defined (any great circle joins them; a value is still returned).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray
from ..errors import InputError


def wrap_longitude_deg(lon_deg: npt.ArrayLike) -> FloatArray:
    """Longitude in [-180, 180)."""
    return np.asarray(np.mod(np.asarray(lon_deg, dtype=float) + 180.0, 360.0) - 180.0)


def unit_vector(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> FloatArray:
    """Direction from the centre of the Earth, ``S + (3,)``: x to (0, 0), y to (0, 90 E), z to the north pole."""
    lat, lon = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def east_north(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Unit vectors to the east and north at a point, in the frame of `unit_vector`."""
    lat, lon = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg))
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    return east, north


def _lat_lon(v: FloatArray) -> tuple[FloatArray, FloatArray]:
    lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return np.asarray(lat), wrap_longitude_deg(np.degrees(np.arctan2(v[..., 1], v[..., 0])))


def distance_km(lat1_deg: npt.ArrayLike, lon1_deg: npt.ArrayLike, lat2_deg: npt.ArrayLike, lon2_deg: npt.ArrayLike) -> FloatArray:
    """Great-circle distance."""
    a, b = np.broadcast_arrays(unit_vector(lat1_deg, lon1_deg), unit_vector(lat2_deg, lon2_deg))
    return np.asarray(RE_KM * np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def azimuth_deg(lat1_deg: npt.ArrayLike, lon1_deg: npt.ArrayLike, lat2_deg: npt.ArrayLike, lon2_deg: npt.ArrayLike) -> FloatArray:
    """Azimuth at point 1 of the great circle to point 2, in [0, 360)."""
    east, north = east_north(lat1_deg, lon1_deg)
    b = unit_vector(lat2_deg, lon2_deg)
    return np.asarray(np.mod(np.degrees(np.arctan2(np.sum(east * b, axis=-1), np.sum(north * b, axis=-1))), 360.0))


def destination(
    lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, azimuth_deg: npt.ArrayLike, distance_km: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Latitude and longitude after going a distance along a great circle."""
    lat, lon, az, arc = np.broadcast_arrays(
        lat_deg, lon_deg, np.radians(azimuth_deg), np.asarray(distance_km, dtype=float) / RE_KM
    )
    east, north = east_north(lat, lon)
    ahead = np.sin(az)[..., None] * east + np.cos(az)[..., None] * north
    return _lat_lon(np.cos(arc)[..., None] * unit_vector(lat, lon) + np.sin(arc)[..., None] * ahead)


def midpoint(
    lat1_deg: npt.ArrayLike, lon1_deg: npt.ArrayLike, lat2_deg: npt.ArrayLike, lon2_deg: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Point half way along the shorter great circle. Raises between antipodes, where it is not defined."""
    middle = unit_vector(lat1_deg, lon1_deg) + unit_vector(lat2_deg, lon2_deg)
    if np.any(np.linalg.norm(middle, axis=-1) < 1.0e-9):  # noqa: PLR2004 (a few mm from the antipode)
        raise InputError("the midpoint of two antipodes is not defined")
    return _lat_lon(middle)


def path_points(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float, n: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Latitude, longitude and distance of ``n`` evenly spaced points from point 1 to point 2, ends included."""
    if n < 2:  # noqa: PLR2004
        raise InputError(f"a path needs at least two points, got {n}")
    along = np.linspace(0.0, float(distance_km(lat1_deg, lon1_deg, lat2_deg, lon2_deg)), n)
    lat, lon = destination(lat1_deg, lon1_deg, azimuth_deg(lat1_deg, lon1_deg, lat2_deg, lon2_deg), along)
    return lat, lon, along


__all__ = [
    "azimuth_deg",
    "destination",
    "distance_km",
    "east_north",
    "midpoint",
    "path_points",
    "unit_vector",
    "wrap_longitude_deg",
]
