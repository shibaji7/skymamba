# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The reference solutions agree with a direct numerical solution of the equations they solve."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from . import closed_forms as cf


@pytest.mark.parametrize("ratio", [0.2, 0.7, 0.95])
def test_parabolic_virtual_height(ratio):
    fc, h0, ym = 9.0e6, 200.0, 100.0
    f = ratio * fc
    # X(h) = (fc/f)^2 (1 - u^2), u = (hm - h)/ym; substitute sqrt(1 - X) = s to remove the singularity at reflection
    u0 = np.sqrt(1.0 - ratio**2)
    delay, _ = quad(
        lambda w: 2.0 * w / np.sqrt(1.0 - (1.0 - (u0 + w * w) ** 2) / ratio**2), 1e-9, np.sqrt(1.0 - u0), epsabs=1e-10
    )
    assert cf.parabolic_virtual_height_km(f, fc, h0, ym) == pytest.approx(h0 + ym * delay, abs=1e-3)


@pytest.mark.parametrize(("f", "fc", "a"), [(5e6, 4e6, 0.02), (5e6, 5.5e6, 0.02), (3e6, 1e6, 0.005), (5e6, 5.2e6, 0.1)])
def test_epstein_layer(f, fc, a):
    k = 2 * np.pi * f / cf.C_KM_S
    q = (fc / f) ** 2

    def rhs(z, y):
        return [y[1], -(k**2) * (1 - q / np.cosh(z / a) ** 2) * y[0]]

    end = 18 * a
    s = solve_ivp(rhs, (end, -end), np.array([np.exp(-1j * k * end), -1j * k * np.exp(-1j * k * end)]), rtol=1e-10, atol=1e-12)
    e, de = s.y[:, -1]
    up, down = 0.5 * (e - de / (1j * k)), 0.5 * (e + de / (1j * k))
    r, t = cf.epstein_reflection_transmission(f, fc, a)
    assert abs(down / up) ** 2 == pytest.approx(r, abs=1e-6)
    assert 1 / abs(up) ** 2 == pytest.approx(t, abs=1e-6)


def test_refractive_index_limits():
    x, y = 0.4, 0.3
    assert np.allclose(cf.refractive_index_squared(x, 0.0, 37.0), 1 - x)
    along = np.sort(cf.refractive_index_squared(x, y, 0.0).real)
    assert np.allclose(along, [1 - x / (1 - y), 1 - x / (1 + y)])
    across = np.sort(cf.refractive_index_squared(x, y, 90.0).real)
    assert np.allclose(across, np.sort([1 - x, 1 - x * (1 - x) / (1 - x - y**2)]))


def test_collisions_absorb():
    assert (np.sqrt(cf.refractive_index_squared(0.4, 0.3, 50.0, 0.05)).imag < 0).all()
