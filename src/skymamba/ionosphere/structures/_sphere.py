# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Distances on the sphere about a centre, their gradients, and patterns that move without changing shape.

A `Frame` is a point on the sphere with a great circle through it. A place is described by its distance along that circle (to the foot
of the perpendicular) and its distance across it, positive to the left: the along-track and cross-track distances of navigation. If the
circle is the magnetic equator of a dipole, the two are magnetic longitude and latitude.

Gradients are exact: with ``v`` the pole of the circle, ``a`` the angle along and ``d`` the angle across,
``grad a = v x p / cos^2 d`` and ``grad d = (v - (v.p) p) / cos d`` on the unit sphere.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy as np
import numpy.typing as npt

from ...constants import RE_KM
from ...contracts import FloatArray
from ...errors import InputError

_COS2_MIN = 1.0e-12  # keeps the two poles of a frame finite; every pattern is centred 90 degrees away from them
M_PER_KM = 1.0e3
_POLE_DEG = 90.0


class Position(NamedTuple):
    """Points, with what the frames need from them computed once."""

    sin_lat: FloatArray
    cos_lat: FloatArray
    sin_lon: FloatArray
    cos_lon: FloatArray
    alt_km: FloatArray
    r_km: FloatArray

    def components(self, vector: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Components (up, east, north) at each point of a fixed vector."""
        x, y, z = (float(c) for c in vector)
        h = x * self.cos_lon + y * self.sin_lon
        return (
            h * self.cos_lat + z * self.sin_lat,
            y * self.cos_lon - x * self.sin_lon,
            z * self.cos_lat - h * self.sin_lat,
        )


def locate(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike) -> Position:
    """Points broadcast to one shape. NaN is allowed and gives NaN."""
    lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
    if (np.abs(lat) > _POLE_DEG).any():
        raise InputError("a latitude is beyond 90 degrees")
    phi, lam = np.radians(lat), np.radians(lon)
    return Position(np.sin(phi), np.cos(phi), np.sin(lam), np.cos(lam), alt, RE_KM + alt)


class Horizontal(NamedTuple):
    """A quantity that depends on latitude and longitude, with its derivatives per km towards east and north."""

    value: FloatArray
    east: FloatArray
    north: FloatArray


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """Cross product of two single vectors (`numpy.cross` is ten times slower on them)."""
    (ax, ay, az), (bx, by, bz) = a.tolist(), b.tolist()
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


@dataclass(frozen=True)
class Frame:
    """A centre, a great circle through it, and the radius at which distances are measured."""

    up: FloatArray
    """Unit vector from the centre of the Earth to the centre of the frame."""
    ahead: FloatArray
    """Horizontal unit vector there, along the circle."""
    left: FloatArray
    """Horizontal unit vector there, 90 degrees left of ``ahead``: the pole of the circle."""
    radius_km: float

    @classmethod
    @functools.lru_cache(maxsize=256)  # rays ask for the same frames thousands of times
    def at(cls, lat_deg: float, lon_deg: float, azimuth_deg: float, radius_km: float) -> Self:
        """Frame at a point, with its circle leaving towards ``azimuth_deg`` (clockwise from north)."""
        (sp, sl, sa), (cp, cl, ca) = (f(np.radians([lat_deg, lon_deg, azimuth_deg])) for f in (np.sin, np.cos))
        up = np.array([cp * cl, cp * sl, sp])
        ahead = sa * np.array([-sl, cl, 0.0]) + ca * np.array([-sp * cl, -sp * sl, cp])
        return cls(up, ahead, _cross(up, ahead), radius_km)

    def along(self, pos: Position) -> Horizontal:
        """Distance along the circle, km, between minus and plus half its length (it jumps on the far side of the Earth)."""
        up, east, north = pos.components(self.left)
        angle = np.arctan2(pos.components(self.ahead)[0], pos.components(self.up)[0])
        scale = self.radius_km / (pos.r_km * np.maximum(1.0 - up * up, _COS2_MIN))
        return Horizontal(self.radius_km * angle, scale * north, -scale * east)

    def across(self, pos: Position) -> Horizontal:
        """Distance to the left of the circle, km."""
        up, east, north = pos.components(self.left)
        scale = self.radius_km / (pos.r_km * np.sqrt(np.maximum(1.0 - up * up, _COS2_MIN)))
        return Horizontal(self.radius_km * np.arcsin(np.clip(up, -1.0, 1.0)), scale * east, scale * north)


def _turn(vector: FloatArray, axis: FloatArray, angle: float) -> FloatArray:
    """Rotate a vector about a unit axis (Rodrigues)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(vector * c + _cross(axis, vector) * s + axis * (axis @ vector) * (1.0 - c))


@dataclass(frozen=True)
class Motion:
    """A steady motion of a whole pattern: a rotation of the sphere, and a rise."""

    axis: FloatArray
    rate_rad_s: float
    rise_km_s: float = 0.0

    @classmethod
    def along(cls, frame: Frame, speed_m_s: float, rise_m_s: float = 0.0) -> Self:
        """Motion of the centre of ``frame`` along its circle at ``speed_m_s``."""
        return cls(frame.left, speed_m_s / M_PER_KM / frame.radius_km, rise_m_s / M_PER_KM)

    def moved(self, frame: Frame, time_s: float) -> Frame:
        """The frame after ``time_s``."""
        angle = self.rate_rad_s * time_s
        if angle == 0.0:
            return frame
        up, ahead, left = (_turn(v, self.axis, angle) for v in (frame.up, frame.ahead, frame.left))
        return replace(frame, up=up, ahead=ahead, left=left)

    def rate(self, pos: Position, gradient_km: FloatArray) -> FloatArray:
        """Rate of change at fixed points of a moving pattern with this gradient: ``-velocity . gradient``."""
        out = -self.rise_km_s * gradient_km[..., 2]
        if self.rate_rad_s != 0.0:
            _, east, north = pos.components(self.axis)
            out -= self.rate_rad_s * pos.r_km * (north * gradient_km[..., 0] - east * gradient_km[..., 1])
        return np.asarray(out)
