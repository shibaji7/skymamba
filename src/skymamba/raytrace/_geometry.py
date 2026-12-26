# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Positions and directions on a spherical Earth.

Earth-centred Cartesian axes: x through latitude 0, longitude 0; y through longitude 90 east; z through the north pole. Everything
broadcasts; vectors have a last axis of 3.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray

Basis = tuple[FloatArray, FloatArray, FloatArray]


def enu_basis(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> Basis:
    """Unit vectors east, north and up. At a pole the longitude given decides which way is east."""
    lat, lon = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg))
    sa, ca, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    east = np.stack([-so, co, np.zeros_like(so)], axis=-1)
    north = np.stack([-sa * co, -sa * so, ca], axis=-1)
    up = np.stack([ca * co, ca * so, sa], axis=-1)
    return east, north, up


def to_cartesian(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike) -> FloatArray:
    """Earth-centred Cartesian position, km."""
    up = enu_basis(lat_deg, lon_deg)[2]
    return np.asarray((RE_KM + np.asarray(alt_km, dtype=float))[..., None] * up)


def to_spherical(xyz_km: FloatArray, near_lon_deg: float = 0.0) -> Basis:
    """Latitude and longitude in degrees and height in km.

    The longitude is given within 180 degrees of ``near_lon_deg``, so that a path does not jump at the date line and keeps the
    convention (0 to 360 or -180 to 180) of the place it started from.
    """
    x, y, z = xyz_km[..., 0], xyz_km[..., 1], xyz_km[..., 2]
    rho = np.hypot(x, y)
    lon = np.degrees(np.arctan2(y, x))
    lon = lon - 360.0 * np.round((lon - near_lon_deg) / 360.0)
    return np.degrees(np.arctan2(z, rho)), lon, np.hypot(rho, z) - RE_KM


def enu_to_cartesian(vector_enu: FloatArray, basis: Basis) -> FloatArray:
    """Turn an (east, north, up) vector into Cartesian components."""
    e, n, u = basis
    return np.asarray(vector_enu[..., 0:1] * e + vector_enu[..., 1:2] * n + vector_enu[..., 2:3] * u)


def cartesian_to_enu(vector: FloatArray, basis: Basis) -> FloatArray:
    """Components of a Cartesian vector along east, north and up."""
    return np.stack([np.sum(vector * b, axis=-1) for b in basis], axis=-1)


def direction_enu(elevation_deg: npt.ArrayLike, azimuth_deg: npt.ArrayLike) -> FloatArray:
    """Unit vector (east, north, up) of an elevation above the horizon and an azimuth clockwise from north."""
    el, az = np.broadcast_arrays(np.radians(elevation_deg), np.radians(azimuth_deg))
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)


def elevation_azimuth_deg(vector_enu: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Elevation and azimuth (0 to 360, clockwise from north) of an (east, north, up) vector; the azimuth of the vertical is 0."""
    e, n, u = vector_enu[..., 0], vector_enu[..., 1], vector_enu[..., 2]
    return np.degrees(np.arctan2(u, np.hypot(e, n))), np.degrees(np.arctan2(e, n)) % 360.0


def great_circle(
    lat1_deg: npt.ArrayLike, lon1_deg: npt.ArrayLike, lat2_deg: npt.ArrayLike, lon2_deg: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Range along the ground in km from point 1 to point 2, and the bearing at point 1 (0 to 360, clockwise from north).

    Uses the arctangent of the components of point 2 in the local axes of point 1, which is accurate at every distance.
    """
    e, n, u = cartesian_to_enu(enu_basis(lat2_deg, lon2_deg)[2], enu_basis(lat1_deg, lon1_deg)).T
    return np.asarray(RE_KM * np.arctan2(np.hypot(e, n), u)).T, np.asarray(np.degrees(np.arctan2(e, n)) % 360.0).T


def destination(
    lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, distance_km: npt.ArrayLike, bearing_deg: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Latitude and longitude of the point at a distance along the ground and a bearing from a point: the inverse of `great_circle`."""
    e, n, u = enu_basis(lat_deg, lon_deg)
    angle, bearing = np.broadcast_arrays(np.asarray(distance_km, dtype=float) / RE_KM, np.radians(bearing_deg))
    level = np.sin(bearing)[..., None] * e + np.cos(bearing)[..., None] * n
    lat, lon, _ = to_spherical(
        RE_KM * (np.cos(angle)[..., None] * u + np.sin(angle)[..., None] * level),
        float(np.mean(np.asarray(lon_deg, dtype=float))),
    )
    return lat, lon
