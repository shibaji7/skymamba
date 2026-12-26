# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""One hop under a quasi-parabolic layer, derived here and without any solver.

The layer is ``ne = peak (1 - ((r - rm)/ym)^2 (rb/r)^2)`` above its base ``rb = rm - ym`` (Croft and Hoogasian 1968, Radio Science 3, 69).
With ``rho = f/fc``, ``q = (rb/(rho ym))^2`` and Bouguer's constant ``a = R cos(elevation)``,

    r^2 n^2 - a^2 = Q(r) = A r^2 + B r + C,   A = 1 - 1/rho^2 + q,   B = -2 rm q,   C = q rm^2 - a^2 .

The angle at the centre is the integral of a/(r sqrt(Q)) dr and the group path that of r/sqrt(Q) dr. Below the base Q = r^2 - a^2, a
straight line. Inside, u = 1/r turns the first into the integral of a/sqrt(C u^2 + B u + A) du, and both are standard. The ray goes
through when Q has no zero, B^2 < 4 A C.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

RE_KM = 6371.0


def hop(freq_hz, elevation_deg, critical_hz, peak_km, half_km):
    """Ground range and group path, km."""
    rm, rb, el = RE_KM + peak_km, RE_KM + peak_km - half_km, np.radians(elevation_deg)
    a, rho = RE_KM * np.cos(el), freq_hz / critical_hz
    q = (rb / (rho * half_km)) ** 2
    A, B, C = 1 - 1 / rho**2 + q, -2 * rm * q, q * rm**2 - a**2
    root, qb = np.sqrt(B * B - 4 * A * C), np.sqrt(rb**2 - a**2)
    angle = np.arccos(a / rb) - el + a / np.sqrt(C) * np.log((2 * np.sqrt(C) * qb / rb + 2 * C / rb + B) / root)
    inside = -qb / A - B / (2 * A) * np.log(root / abs(2 * np.sqrt(A) * qb + 2 * A * rb + B)) / np.sqrt(A)
    return 2 * RE_KM * angle, 2 * (qb - RE_KM * np.sin(el) + inside)


def highest_elevation_deg(freq_hz, critical_hz, peak_km, half_km):
    """Elevation above which a ray goes through; 90 below the critical frequency."""
    if freq_hz <= critical_hz:
        return 90.0
    rm, rho = RE_KM + peak_km, freq_hz / critical_hz
    q = ((rm - half_km) / (rho * half_km)) ** 2
    a2 = q * rm**2 - (rm * q) ** 2 / (1 - 1 / rho**2 + q)
    return float(np.degrees(np.arccos(np.sqrt(a2) / RE_KM))) if a2 < RE_KM**2 else 0.0


def skip(freq_hz, critical_hz, peak_km, half_km, min_elevation_deg=1.0):
    """Shortest ground range and its elevation, above the critical frequency."""
    top = highest_elevation_deg(freq_hz, critical_hz, peak_km, half_km)
    grid = min_elevation_deg + (top - min_elevation_deg) * np.linspace(0, 1, 2001)[:-1]
    k = int(np.argmin([hop(freq_hz, e, critical_hz, peak_km, half_km)[0] for e in grid]))
    best = minimize_scalar(
        lambda e: hop(freq_hz, e, critical_hz, peak_km, half_km)[0],
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return best.fun, best.x


def muf_hz(distance_km, critical_hz, peak_km, half_km, highest=3.2):
    """Frequency whose skip distance is the length of the path."""
    return brentq(lambda f: skip(f, critical_hz, peak_km, half_km)[0] - distance_km, 1.0001 * critical_hz, highest * critical_hz)
