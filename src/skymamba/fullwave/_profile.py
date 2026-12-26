# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Density, collision frequency and magnetic field against height, as the one-dimensional solvers read them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium
from ..errors import GridError, InputError

MIN_POINTS = 2


@dataclass(frozen=True)
class Profile:
    """A checked profile, linear between its ``n`` heights. A height given twice is a jump. Outside it there is free space."""

    z_m: FloatArray
    ne_m3: FloatArray
    nu_hz: FloatArray
    b_xyz_t: FloatArray | None
    """Magnetic field ``(n, 3)``: along the horizontal direction of travel (x), to its left (y), up (z)."""


@dataclass(frozen=True)
class VerticalProfile:
    """A vertical cut through a medium, in the form the solvers take it."""

    z_m: FloatArray
    ne_m3: FloatArray
    nu_hz: FloatArray | None
    b_enu_t: FloatArray | None
    """Magnetic field, tesla, ``(n, 3)`` (east, north, up)."""


def vertical_profile(
    medium: Medium, z_m: npt.ArrayLike, *, lat_deg: float = 0.0, lon_deg: float = 0.0, time_s: float = 0.0
) -> VerticalProfile:
    """Read a medium along a vertical line at the heights ``z_m`` (metres above the ground)."""
    z = np.atleast_1d(np.asarray(z_m, dtype=float))
    state = medium.state(lat_deg, lon_deg, z / 1.0e3, time_s)
    return VerticalProfile(z, state.ne_m3, state.nu_hz, state.b_t)


def incidence_axes(azimuth_deg: float) -> FloatArray:
    """Rows: x along ``azimuth_deg`` (clockwise from north), y to its left, z up, each as (east, north, up)."""
    a = np.radians(azimuth_deg)
    s, c = np.sin(a), np.cos(a)
    return np.array([[s, c, 0.0], [-c, s, 0.0], [0.0, 0.0, 1.0]])


def _heights(z_m: npt.ArrayLike) -> FloatArray:
    z = np.asarray(z_m, dtype=float)
    if z.ndim != 1 or z.size < MIN_POINTS:
        raise GridError("z_m must be one-dimensional with at least two heights")
    if not np.isfinite(z).all() or (np.diff(z) < 0).any() or z[-1] <= z[0] or (z[2:] == z[:-2]).any():
        raise GridError("z_m must be finite and increasing; a height may be given twice, to mark a jump")
    return z


def _column(name: str, value: npt.ArrayLike, n: int) -> FloatArray:
    v = np.asarray(value, dtype=float)
    if v.shape not in {(), (n,)}:
        raise InputError(f"{name} has shape {v.shape}, expected one value or {n}")
    if not np.isfinite(v).all() or (v < 0).any():
        raise InputError(f"{name} must be finite and not negative")
    return np.broadcast_to(v, (n,)).copy()


def make_profile(
    z_m: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    nu_hz: npt.ArrayLike | None = None,
    b_enu_t: npt.ArrayLike | None = None,
    azimuth_deg: float = 90.0,
) -> Profile:
    """Check the arguments common to the solvers and turn the magnetic field into the axes of the wave."""
    z = _heights(z_m)
    ne = _column("ne_m3", ne_m3, z.size)
    nu = _column("nu_hz", 0.0 if nu_hz is None else nu_hz, z.size)
    if b_enu_t is None:
        return Profile(z, ne, nu, None)
    b = np.asarray(b_enu_t, dtype=float)
    if b.shape not in {(3,), (z.size, 3)} or not np.isfinite(b).all():
        raise InputError(f"b_enu_t must be finite with shape (3,) or ({z.size}, 3), got shape {b.shape}")
    return Profile(z, ne, nu, np.broadcast_to(b, (z.size, 3)) @ incidence_axes(azimuth_deg).T)
