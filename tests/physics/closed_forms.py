# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Exact answers, written from the textbook equations and without importing any solver. `test_closed_forms.py` checks them numerically."""

from __future__ import annotations

import numpy as np

C_KM_S = 299792.458


def parabolic_virtual_height_km(freq_hz, critical_hz, base_km, half_thickness_km):
    """Virtual height at vertical incidence below a parabolic layer, no field (Davies 1990, Ionospheric Radio, ch. 5).

    h' = h0 + (ym/2)(f/fc) ln((fc + f)/(fc - f)), with h0 the base of the layer.
    """
    r = np.asarray(freq_hz, dtype=float) / critical_hz
    return base_km + 0.5 * half_thickness_km * r * np.log((1.0 + r) / (1.0 - r))


def epstein_reflection_transmission(freq_hz, critical_hz, scale_km):
    """Power reflection and transmission of a collisionless layer X = X0 sech^2(z/a) at vertical incidence, no field.

    The wave equation is that of a particle meeting the potential U0/cosh^2(x/a) (Landau and Lifshitz, Quantum Mechanics, section 25,
    problem 4): with k the free-space wavenumber and s = 4 k^2 X0 a^2 - 1,
    T = sinh^2(pi k a) / (sinh^2(pi k a) + cosh^2(pi sqrt(s) / 2)), cosh becoming cos for s < 0.
    """
    k = 2.0 * np.pi * freq_hz / C_KM_S
    q = (critical_hz / freq_hz) ** 2
    s = 4.0 * k**2 * q * scale_km**2 - 1.0
    top = np.cosh(0.5 * np.pi * np.sqrt(s)) if s > 0 else np.cos(0.5 * np.pi * np.sqrt(-s))
    ratio = (top / np.sinh(np.pi * k * scale_km)) ** 2
    t = 1.0 / (1.0 + ratio)
    return 1.0 - t, t


def dielectric_tensor(x, y, z=0.0):
    """Cold-plasma relative permittivity for exp(+i w t), field along the third axis; x = (fp/f)^2, y = fB/f, z = nu/w.

    From the electron's equation of motion m(iw + nu)v = -e(E + v x B), with e > 0.
    """
    u = 1.0 - 1j * z
    d = u * u - y * y
    return np.array(
        [[1 - x * u / d, -1j * x * y / d, 0], [1j * x * y / d, 1 - x * u / d, 0], [0, 0, 1 - x / u]],
        dtype=complex,
    )


def refractive_index_squared(x, y, theta_deg, z=0.0):
    """The two values of n^2 for a wave at ``theta_deg`` to the field, from det(n^2 (I - kk) - eps) = 0 and not from Appleton's formula."""
    eps = dielectric_tensor(x, y, z)
    t = np.radians(theta_deg)
    k = np.array([np.sin(t), 0.0, np.cos(t)])
    # transverse projection of the inverse tensor: the eigenvalues are 1/n^2
    e1, e2 = np.array([np.cos(t), 0.0, -np.sin(t)]), np.array([0.0, 1.0, 0.0])
    inv = np.linalg.inv(eps)
    basis = np.stack([e1, e2])
    assert abs(k @ e1) < 1e-12
    return 1.0 / np.linalg.eigvals(basis @ inv @ basis.T)
