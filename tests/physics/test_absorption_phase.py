# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Excess phase at vertical incidence against closed forms: slab, exponential D region, parabolic layer, Faraday rotation."""

import numpy as np
import pytest
from scipy import constants
from scipy.integrate import quad

from skymamba.absorption import vertical_excess_phase
from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, ParabolicLayer, UniformMedium

from .absorption_cases import C_KM_S, DRegion, density, gyro_hz, index

SITE = {"lat_deg": 10.0, "lon_deg": 20.0}


@pytest.mark.parametrize("b", [(0.0, 2e-5, -4.5e-5), (1e-5, 3e-5, 0.0), (0.0, 0.0, 5e-5)])
@pytest.mark.parametrize("mode", ["isotropic", "O", "X"])
def test_uniform_slab(mode, b):
    """k (Re n - 1) times the thickness, with n from the dielectric tensor."""
    f, ne, nu, strength = np.array([4e6, 9e6]), 5e10, 3e6, np.linalg.norm(b)
    theta = np.degrees(np.arccos(b[2] / strength))
    medium = UniformMedium(ne_m3=ne, nu_hz=nu, b_enu_t=b)
    got = vertical_excess_phase(medium, f, mode=Mode(mode), top_km=120.0, **SITE)
    expected = [120.0 * 2 * np.pi * k / C_KM_S * (index(k, ne, nu, strength, theta, mode).real - 1) for k in f]
    assert np.allclose(got, expected, rtol=1e-10)
    twice = vertical_excess_phase(medium, f, mode=Mode(mode), top_km=120.0, two_way=True, **SITE)
    assert np.allclose(twice, 2 * got, rtol=1e-14)


@pytest.mark.parametrize(("mode", "sign"), [("isotropic", 0), ("O", 1), ("X", -1)])
def test_exponential_d_region(mode, sign):
    """Field along the vertical, thin plasma: the integral of -X q/(2 (q^2 + Z^2)) with X = x0 u, Z = z0/u and u = exp(a h)."""
    f, top, b, a_km = 6e6, 95.0, 5e-5, 0.15
    m = DRegion(n0_m3=1e-3, beta_km=a_km, nu_scale_km=1 / a_km, b_enu_t=(0.0, 0.0, b))
    q, z0, x0 = 1 + sign * gyro_hz(b) / f, m.nu0_hz / (2 * np.pi * f), m.n0_m3 / density(f)
    low, high = (u - z0 / q * np.arctan(q * u / z0) for u in (1.0, np.exp(a_km * top)))
    expected = -np.pi * f / C_KM_S * x0 / (a_km * q) * (high - low)
    assert vertical_excess_phase(m, [f], mode=Mode(mode), top_km=top, **SITE)[0] == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize("nu_m", [1e5, 3.3e6, 2e7])
def test_sen_wyller_slab_against_the_mean_over_energies(nu_m):
    """Re n from 1 - X <1/(1 - i Z u)>, the mean over a Maxwellian by quadrature. The medium holds 5/2 nu_m."""
    f, ne = 5e6, 3e10
    z, norm = nu_m / (2 * np.pi * f), 8 / (3 * np.sqrt(np.pi))
    re, im = (
        quad(lambda v, k=k: norm * v**4 * np.exp(-(v**2)) * [1, z * v**2][k] / (1 + (z * v**2) ** 2), 0, 9)[0] for k in (0, 1)
    )
    n = np.sqrt(1 - ne / density(f) * (re + 1j * im))
    medium = UniformMedium(ne_m3=ne, nu_hz=2.5 * nu_m)
    got = vertical_excess_phase(medium, [f], mode=Mode.ISOTROPIC, model="sen_wyller", top_km=10.0, **SITE)
    assert got[0] == pytest.approx(10 * 2 * np.pi * f / C_KM_S * (n.real - 1), rel=1e-8)


def test_through_a_parabolic_layer():
    """Without collisions, f above fc: with r = fc/f and s = z/ym, the integral of sqrt(1 - r^2 (1 - s^2)) from s = -1 to 1."""
    fc, f, ym = 6e6, 9e6, 60.0
    r2 = (fc / f) ** 2
    root = np.sqrt(1 - r2)
    length = ym * (1 + (1 - r2) / np.sqrt(r2) * np.arcsinh(np.sqrt(r2) / root))
    medium = ParabolicLayer(nu_hz=0.0, peak_ne_m3=density(fc), peak_km=300.0, half_thickness_km=ym)
    got = vertical_excess_phase(medium, [f], mode=Mode.ISOTROPIC, top_km=400.0, **SITE)
    assert got[0] == pytest.approx(2 * np.pi * f / C_KM_S * (length - 2 * ym), rel=1e-6)


def test_half_the_difference_of_o_and_x_is_faraday_rotation():
    """First order in 1/f^2: e^3/(8 pi^2 eps0 m^2 c f^2) times the integral of N B along the way. The rest falls with f^2."""
    b, tops = (0.0, 2e-5, -4.5e-5), 1000.0
    layer = ChapmanLayer(nu_hz=0.0, b_enu_t=b)
    column = quad(lambda h: float(layer.state(0.0, 0.0, h).ne_m3), 0.0, tops, limit=400, points=[200, 300, 400])[0] * 1e3
    missing = []
    for f in (1e8, 2e8):
        rotation = constants.e**3 * column * 4.5e-5 / (8 * np.pi**2 * constants.epsilon_0 * constants.m_e**2 * constants.c * f**2)
        o, x = (vertical_excess_phase(layer, [f], mode=m, top_km=tops, **SITE)[0] for m in (Mode.O, Mode.X))
        assert x < o < 0
        missing.append(0.5 * (o - x) / rotation - 1)
    assert abs(missing[0]) < 0.01
    assert missing[0] / missing[1] == pytest.approx(4.0, rel=0.05)


def test_no_phase_for_a_reflected_wave_or_outside():
    layer = ParabolicLayer(nu_hz=1e3, peak_ne_m3=density(6e6))
    got = vertical_excess_phase(layer, [5e6, 7e6], mode=Mode.ISOTROPIC, top_km=900.0, **SITE)
    assert np.isnan(got[0]) and got[1] < 0
    assert np.isnan(vertical_excess_phase(layer, [5e6], mode=Mode.ISOTROPIC, top_km=900.0, **SITE)).all()
    with pytest.raises(InputError, match="top_km"):
        vertical_excess_phase(layer, [7e6], mode=Mode.ISOTROPIC, top_km=-1.0, **SITE)
