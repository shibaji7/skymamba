# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Doppler shift of a ray in an ionosphere that changes with time.

By Fermat's principle the phase path between two fixed points changes, to first order, only through the medium and not through the
shift of the ray itself (Bennett 1967, J. Atmos. Terr. Phys. 29, 887-891). With the Hamiltonian ``H`` of the ray and the group path
``tau``, and with ``X = (fp/f)^2``,

.. math:: dP/dt = \int (\partial n/\partial t) \cos\alpha\, ds = -\int \frac{H_X}{T} \frac{\partial X}{\partial t} d\tau

where alpha is the angle between ray and wave normal and ``T`` the rate of the group path (`skymamba.raytrace.magnetoionic`). Without a
magnetic field ``H_X / T`` is 1/2. For the O and X waves the magnetic field is taken as constant in time.

**Sign:** the shift is ``-(f/c) dP/dt``: positive when the phase path becomes shorter (a reflecting layer that comes down).
"""

from __future__ import annotations

import numpy as np

from ..constants import C_KM_S
from ..contracts import FloatArray, Medium, Mode, RayPath
from ..errors import GridError, InputError, MissingInputError
from ..physics.appleton_hartree import refractive_index_squared
from . import _geometry as geo
from .magnetoionic import equations_for
from .ray3d import Equations, Settings, Source

_NODES, _WEIGHTS = (0.5 * (v + shift) for v, shift in zip(np.polynomial.legendre.leggauss(4), (1.0, 0.0), strict=True))
_POINT = slice(0, 6)  # position and momentum in the state of a ray


def _states(equations: Equations, ray: RayPath) -> FloatArray:
    """States of the ray at its points: position, and index times wave normal."""
    m = equations.medium.state(ray.lat_deg, ray.lon_deg, ray.alt_km, equations.source.time_s)
    strength, angle = np.zeros(ray.alt_km.shape), np.zeros(ray.alt_km.shape)
    if ray.mode is not Mode.ISOTROPIC:
        if m.b_t is None:
            raise InputError("the Doppler shift of an O or X ray needs the magnetic field: the medium gives none (b_t)")
        strength = np.linalg.norm(m.b_t, axis=1)
        cos = np.einsum("ij,ij->i", m.b_t, ray.direction) / np.where(strength > 0, strength, 1.0)
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    n2 = refractive_index_squared(ray.freq_hz, m.ne_m3, mode=ray.mode, b_t=strength, theta_deg=angle).real
    y = np.zeros((ray.alt_km.size, equations.n_state))
    y[:, :3] = geo.to_cartesian(ray.lat_deg, ray.lon_deg, ray.alt_km)
    normal = geo.enu_to_cartesian(ray.direction, geo.enu_basis(ray.lat_deg, ray.lon_deg))
    y[:, 3:6] = np.sqrt(np.maximum(n2, 0.0))[:, None] * normal
    return y


def _between_points(equations: Equations, ray: RayPath) -> FloatArray:
    """States (4 (n - 1), ...) at the quadrature nodes of each piece of the path, from the cubic that fits its ends."""
    y = _states(equations, ray)
    rate = equations(y)[:, _POINT]
    h, s, v = np.diff(ray.group_path_km)[:, None, None], _NODES[None, :, None], y[:, _POINT]
    ends = v[:-1, None] + (v[1:, None] - v[:-1, None]) * s**2 * (3 - 2 * s)
    out = np.zeros((h.size, _NODES.size, y.shape[1]))
    out[..., _POINT] = ends + h * s * (1 - s) * (rate[:-1, None] * (1 - s) - rate[1:, None] * s)
    return out.reshape(-1, y.shape[1])


def phase_path_rate_km_s(medium: Medium, ray: RayPath, *, time_s: float | None = None) -> float:
    """Rate of change of the phase path between the two ends of a ray, km/s (positive: it grows).

    Parameters
    ----------
    medium
        The ionosphere in which the ray was traced, with its rate of change ``dne_dt_m3_s``.
    ray
        A ray from `skymamba.raytrace.ray3d` or `skymamba.raytrace.magnetoionic`.
    time_s
        Time at which the rate is wanted; None takes the time of the ray from its ``meta``.
    """
    if time_s is None:
        if "time_s" not in ray.meta:
            raise MissingInputError("the ray does not say when it was traced: give time_s")
        time_s = float(ray.meta["time_s"])
    source = Source(ray.freq_hz, float(ray.lat_deg[0]), float(ray.lon_deg[0]), max(float(ray.alt_km[0]), 0.0), time_s)
    equations = equations_for(ray.mode)(medium, source, Settings.read())
    y = _between_points(equations, ray)
    lat, lon, alt = geo.to_spherical(y[:, :3], source.lon_deg)
    rate = medium.state(lat, lon, alt, time_s).dne_dt_m3_s
    if not np.all(np.isfinite(rate)):
        raise GridError("the rate of change of the density is not known everywhere on the ray")
    change = (equations.phase_change(y) * equations.x_per_ne * rate).reshape(-1, _WEIGHTS.size)
    return float(np.diff(ray.group_path_km) @ (change @ _WEIGHTS))


def doppler_shift_hz(medium: Medium, ray: RayPath, *, time_s: float | None = None, two_way: bool = False) -> float:
    """Doppler shift ``-(f/c) dP/dt`` of a ray between fixed ends, Hz.

    ``two_way=True`` doubles it, for a radar whose echo comes back along the same ray. A ray from the ground up and back to the
    ground already holds both ways of a vertical sounding, and then needs no doubling.
    """
    ways = 2.0 if two_way else 1.0
    return -ways * ray.freq_hz / C_KM_S * phase_path_rate_km_s(medium, ray, time_s=time_s)


__all__ = ["doppler_shift_hz", "phase_path_rate_km_s"]
