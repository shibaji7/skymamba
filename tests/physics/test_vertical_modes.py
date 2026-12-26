# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""O and X echoes: a quadrature written here with the index from the dielectric tensor, and the exact reflection conditions."""

import itertools
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.contracts import MediumState, Mode, RayStatus
from skymamba.ionosphere.analytic import ChapmanLayer, ParabolicLayer
from skymamba.raytrace.vertical import ionogram, layer_peaks, reflection_height_km, virtual_height_km
from skymamba.units import density_from_plasma_frequency_m3, gyrofrequency_hz, plasma_frequency_hz

from . import closed_forms as cf

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}
O, X = Mode.O, Mode.X  # noqa: E741
FC = 8.0e6
PEAK = float(density_from_plasma_frequency_m3(FC))


def layer(fb_hz, theta_deg, **more):
    """Parabola from 200 to 300 km in a field with this gyrofrequency and angle to the vertical (pointing down)."""
    b = fb_hz / float(gyrofrequency_hz(1.0))
    t = np.radians(theta_deg)
    level, up = (b, 0.0) if theta_deg == 90 else (b * np.sin(t), -b * np.cos(t))
    if theta_deg == 0:
        level = 0.0
    return ParabolicLayer(peak_ne_m3=PEAK, b_enu_t=(0.6 * level, 0.8 * level, up), **more)


def tensor_index(mode, x, y, theta_deg):
    """n^2 of one wave from the tensor, near and below its reflection (Ratcliffe 1959, the curves of n^2 against X).

    y < 1: O falls from 1 to 0 at x = 1 and is negative just above. The other wave is lower up to its zero at x = 1 - y; near x = 1 it has
    passed its resonance and is above 1, or just below 1 for x > 1.
    y > 1: the X wave has n > 1 up to x = 1 and then falls from 1 to 0 at x = 1 + y, so it is the value nearest to 1.
    """
    low, high = np.sort(cf.refractive_index_squared(x, y, theta_deg).real)
    if y > 1:
        return high if x < 1 or abs(high - 1) < abs(low - 1) else low
    if mode is O:
        return high if x < 1 and high <= 1 else low
    return low


def tensor_group(mode, x, y, theta_deg):
    """(n^2 + f d(n^2)/df / 2)/n, the slope by a fourth-order central difference at fixed density and field."""
    d = 2e-4
    a, b, c, e = (tensor_index(mode, x / s**2, y / s, theta_deg) for s in (1 - 2 * d, 1 - d, 1 + d, 1 + 2 * d))
    n2 = tensor_index(mode, x, y, theta_deg)
    return (n2 + 0.5 * (a - 8 * b + 8 * c - e) / (12 * d)) / np.sqrt(n2)


def reference_height(mode, freq_hz, fb_hz, theta_deg):
    """Virtual and true height in the parabola from the closed reflection condition and scipy.quad."""
    y = fb_hz / freq_hz
    stop = 1.0 if mode is O else (1 - y if y < 1 else 1 + y)
    share = (FC / freq_hz) ** 2
    top = 300.0 - 100.0 * np.sqrt(1.0 - stop / share)
    depth = np.sqrt(top - 200.0)

    def integrand(t):
        u = (top - t * t - 300.0) / 100.0
        return 2 * t * tensor_group(mode, share * (1 - u * u), y, theta_deg)

    middle = [np.sqrt(top - (300 - 100 * np.sqrt(1 - 1 / share)))] if y > 1 else []  # x = 1 on the way to x = 1 + y
    cuts = [1e-4, *middle, depth]
    total = sum(quad(integrand, a, b, epsabs=1e-7, limit=200)[0] for a, b in itertools.pairwise(cuts))
    return 200.0 + total + 1e-4 * integrand(1e-3), top  # the integrand is constant near its end


@pytest.mark.parametrize("theta_deg", [20.0, 45.0, 70.0, 90.0])
@pytest.mark.parametrize("mode", [O, X])
@pytest.mark.parametrize("freq_hz", [3e6, 5e6, 7.5e6])
def test_heights_against_the_tensor(mode, theta_deg, freq_hz):
    virtual, true = reference_height(mode, freq_hz, 1.4e6, theta_deg)
    medium = layer(1.4e6, theta_deg)
    assert reflection_height_km(medium, freq_hz, mode=mode, **SITE) == pytest.approx(true, abs=1e-9)
    assert virtual_height_km(medium, freq_hz, mode=mode, **SITE) == pytest.approx(virtual, abs=1e-4)


def test_o_mode_across_the_field_is_isotropic():
    f = np.linspace(1e6, 7.99e6, 50)
    a, b = (virtual_height_km(layer(1.4e6, 90.0), f, mode=m, **SITE) for m in (O, Mode.ISOTROPIC))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


def test_no_field_makes_all_modes_equal():
    f = np.linspace(1e6, 7.9e6, 9)
    gram = ionogram(layer(0.0, 0.0), f, modes=list(Mode), **SITE)
    np.testing.assert_allclose(gram.virtual_height_km, gram.virtual_height_km[[0, 0, 0]], rtol=0, atol=1e-6)


def test_critical_frequencies_of_o_and_x():
    """X = 1 - Y at the peak gives fx^2 - fx fB = fo^2 exactly, so fx - fo = fB/2 + fB^2/(8 fo) - ..."""
    medium, fb = layer(1.4e6, 30.0), 1.4e6
    fo, fx = (float(layer_peaks(medium, mode=m, **SITE).critical_hz[0]) for m in (O, X))
    assert fo == pytest.approx(FC, rel=1e-12)
    assert fx**2 - fx * fb == pytest.approx(fo**2, rel=1e-12)
    assert fx - fo == pytest.approx(fb / 2, abs=fb**2 / (8 * fo) * 1.01)
    gram = ionogram(medium, [fo * 0.99999, fo * 1.00001, fx * 0.99999, fx * 1.00001], **SITE)
    echo = gram.status == RayStatus.REFLECTED
    np.testing.assert_array_equal(echo, [[True, False, False, False], [True, True, True, False]])


def test_x_reflects_below_o():
    gram = ionogram(layer(1.4e6, 30.0), np.linspace(2e6, 7.9e6, 30), **SITE)
    assert np.all(gram.reflection_height_km[1] < gram.reflection_height_km[0])


# ---------------------------------------------------------------- below the gyrofrequency


@pytest.mark.parametrize("theta_deg", [30.0, 60.0, 90.0])
def test_x_below_the_gyrofrequency_turns_at_one_plus_y(theta_deg):
    f, fb = 1.0e6, 1.4e6
    medium = layer(fb, theta_deg)
    virtual, true = reference_height(X, f, fb, theta_deg)
    top = reflection_height_km(medium, f, mode=X, **SITE)
    assert top == pytest.approx(true, abs=1e-9)
    assert (plasma_frequency_hz(medium.profile(np.array(top))[0]) / f) ** 2 == pytest.approx(1 + fb / f, rel=1e-9)
    assert top > reflection_height_km(medium, f, mode=O, **SITE)
    assert virtual_height_km(medium, f, mode=X, **SITE) == pytest.approx(virtual, abs=1e-3)


@pytest.mark.parametrize("freq_hz", [1.0e6, 5.0e6])
def test_vertical_field(freq_hz):
    """Along the field n^2 = 1 - X/(1 + Y) for O and 1 - X/(1 - Y) for X, so h' follows from a parabola with another peak."""
    fb = 1.4e6
    medium, y = layer(fb, 0.0), fb / freq_hz
    x = (plasma_frequency_hz(medium.profile(np.array(reflection_height_km(medium, freq_hz, mode=O, **SITE)))[0]) / freq_hz) ** 2
    assert x == pytest.approx(1 + y, rel=1e-9)
    share = (FC / freq_hz) ** 2 / (1 + y)
    # n n' = 1 - X/(1+Y) + X/(1+Y) - (X/2) Y/(1+Y)^2, as f d/df of X/(1+Y) is -2X/(1+Y) + XY/(1+Y)^2
    top = 300.0 - 100.0 * np.sqrt(1 - 1 / share)

    def integrand(t):
        q = share * (1 - ((top - t * t - 300.0) / 100.0) ** 2)
        return 2 * t * (1 - 0.5 * q * y / (1 + y)) / np.sqrt(1 - q)

    expected = 200.0 + quad(integrand, 0, np.sqrt(top - 200.0), epsabs=1e-9)[0]
    assert virtual_height_km(medium, freq_hz, mode=O, **SITE) == pytest.approx(expected, abs=1e-5)
    x_mode = ionogram(medium, [freq_hz], modes=[X], **SITE)
    assert x_mode.status[0, 0] is (RayStatus.PENETRATED if y > 1 else RayStatus.REFLECTED)


@dataclass(frozen=True)
class Dipole:
    """A layer in a field that decreases with height as a dipole does, 1.5 MHz at the ground."""

    layer: ChapmanLayer

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        fb = 1.5e6 * (6371.0 / (6371.0 + np.asarray(alt_km))) ** 3
        b = fb[..., None] / float(gyrofrequency_hz(1.0)) * np.array([0.0, 0.6, -0.8])
        return MediumState(m.ne_m3, m.grad_ne_m3_km, m.dne_dt_m3_s, None, b)


def test_cyclotron_resonance_gives_no_echo():
    """1.35 MHz is below fB at the ground and equals it near 229 km: with plasma there the X wave meets n = infinity."""
    alt = 6371.0 * ((1.5 / 1.35) ** (1 / 3) - 1)
    assert 200 < alt < 260
    thin = Dipole(ChapmanLayer(peak_ne_m3=float(density_from_plasma_frequency_m3(1.5e6)), peak_km=300.0, scale_km=50.0))
    gram = ionogram(thin, [1.35e6, 1.6e6], modes=[X], **SITE)
    assert list(gram.status[0]) == [RayStatus.FAILED, RayStatus.REFLECTED]
    assert np.isnan(gram.virtual_height_km[0, 0])
    assert np.isnan(gram.reflection_height_km[0, 0])
    # without plasma at that height nothing happens there
    high = Dipole(ChapmanLayer(peak_ne_m3=1e12, peak_km=600.0, scale_km=10.0))
    assert ionogram(high, [1.35e6], modes=[X], **SITE).status[0, 0] is RayStatus.REFLECTED


def test_field_that_changes_with_height():
    """At the X reflection the local gyrofrequency counts."""
    medium, f = Dipole(ChapmanLayer()), 6e6
    h = reflection_height_km(medium, f, mode=X, **SITE)
    m = medium.state(0.0, 0.0, np.array(h))
    fb = float(gyrofrequency_hz(np.linalg.norm(m.b_t)))
    assert (plasma_frequency_hz(m.ne_m3) / f) ** 2 == pytest.approx(1 - fb / f, rel=1e-10)
