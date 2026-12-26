# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Phase screens against closed forms: Gaussian beam, diffraction orders of a sinusoid, a lens; and exact slab propagation."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

from skymamba.errors import AccuracyWarning, GridError, InputError, ValidityWarning
from skymamba.fullwave import phase_screen as ps
from skymamba.fullwave.layers1d import Z0_OHM, reflection_transmission
from skymamba.parameters import load_parameters
from skymamba.units import density_from_plasma_frequency_m3

C = 299792458.0
F = 30e6
K = 2 * np.pi * F / C
PERIODIC = load_parameters(overrides={"phase_screen.edge_fraction": 0.0})


def gaussian(x, z, waist, curvature=0.0):
    """Paraxial beam in one transverse dimension: exp(-x^2/w0^2 + i K C x^2/2) at z = 0, times exp(-i K z) (Siegman 1986, Lasers).

    With 1/q0 = -C - 2i/(K w0^2) for exp(+i omega t), u = sqrt(q0/(q0 + z)) exp(-i K x^2/(2 (q0 + z))).
    """
    q0 = 1 / (-curvature - 2j / (K * waist**2))
    return np.sqrt(1 / (1 + z / q0)) * np.exp(-0.5j * K * x**2 / (q0 + z) - 1j * K * z)


def exact_beam(x, z, waist, curvature=0.0):
    """The same beam without the paraxial approximation, times exp(i K z): an integral over its plane waves."""
    q0 = 1 / (-curvature - 2j / (K * waist**2))

    def wave(k):
        return (
            np.sqrt(2 * q0 / (np.pi * 1j * K))
            * np.exp(0.5j * q0 * k * k / K - 1j * (np.sqrt(K * K - k * k) - K) * z)
            * np.cos(k * x)
        )

    top = 12 * np.sqrt(1 / waist**2 + (K * curvature * waist / 2) ** 2)
    return quad(wave, 0, top, epsabs=1e-12, limit=1000, complex_func=True)[0]


def test_gaussian_beam():
    """The paraxial error is about K z sin^4/8; the exact integral is met to rounding of the quadrature."""
    x, waist, z = np.arange(-4096, 4096) * 5.0, 1000.0, 2.0e5
    r = ps.thin_screen(x, 0.0, F, z, field=np.exp(-((x / waist) ** 2)))
    assert np.allclose(r.field_v_m, gaussian(x, z, waist), atol=2e-3)
    spread = np.sqrt(np.sum(x**2 * abs(r.field_v_m) ** 2) / np.sum(abs(r.field_v_m) ** 2))
    assert spread == pytest.approx(0.5 * waist * np.sqrt(1 + (2 * z / (K * waist**2)) ** 2), rel=2e-5)
    for i in (4096, 4300, 4700):
        assert r.field_v_m[i] * np.exp(1j * K * z) == pytest.approx(exact_beam(x[i], z, waist), abs=1e-9)


def test_sinusoidal_screen():
    """exp(i a cos(p x)) is a sum of plane waves of amplitude i^m J_m(a), each with its own vertical wavenumber."""
    x = np.arange(2048) * 5.0
    p, a, z = 2 * np.pi * 8 / (2048 * 5.0), 2.4, 3.0e4
    r = ps.thin_screen(x, a * np.cos(p * x), F, z, params=PERIODIC)
    m = np.arange(-30, 31)
    waves = 1j**m * jv(m, a) * np.exp(1j * np.outer(x, m * p) - 1j * z * np.sqrt(K**2 - (m * p) ** 2))
    assert np.allclose(r.field_v_m, waves.sum(axis=1), atol=1e-10)
    assert np.mean(np.abs(r.field_v_m) ** 2) == pytest.approx(1.0, abs=1e-12)
    orders = np.fft.fft(r.field_v_m) / 2048
    assert np.allclose(np.abs(orders[8 * np.arange(6)]), np.abs(jv(np.arange(6), a)), atol=1e-12)


@pytest.mark.parametrize("curvature", [1 / 5e4, -1 / 5e4])
def test_gaussian_lens(curvature):
    """A quadratic phase K C x^2/2 is a lens of focal length -1/C: more electrons in the middle (C < 0) spread the beam."""
    x, waist, z = np.arange(-4096, 4096) * 5.0, 1500.0, 5.0e4
    r = ps.thin_screen(x, 0.5 * K * curvature * x**2, F, z, field=np.exp(-((x / waist) ** 2)))
    for i in (4096, 4110, 4600):
        assert r.field_v_m[i] * np.exp(1j * K * z) == pytest.approx(exact_beam(x[i], z, waist, curvature), abs=1e-9)
    assert abs(r.field_v_m[4096]) == pytest.approx(abs(gaussian(0.0, z, waist, curvature)), rel=5e-3)
    assert (abs(r.field_v_m[4096]) > 1) == (curvature > 0)


def density(x):
    return density_from_plasma_frequency_m3(F * np.sqrt(x))


def test_uniform_medium():
    """A tilted plane wave keeps its horizontal wavenumber; its vertical one is sqrt(k^2 n^2 - kx^2)."""
    x, z = np.arange(1024) * 5.0, np.array([0, 100.0, 350.0])
    kx = 2 * np.pi * 60 / (1024 * 5.0)
    r = ps.multiple_screens(x, z, np.full((3, 1024), density(0.2)), F, field=np.exp(-1j * kx * x), params=PERIODIC)
    assert np.allclose(r.field_v_m, np.exp(-1j * kx * x - 1j * 350 * np.sqrt(0.8 * K**2 - kx**2)), atol=1e-10)


def test_wave_guided_by_a_bubble():
    """A trough X = X0 + (g x)^2 keeps the beam exp(-x^2/w^2), w^2 = 2/(k g), with the propagation constant beta^2 = k^2 (1 - X0) - k g.

    This is exact for the Helmholtz equation. The split step misses products of tilt and density: z/(4 k^3 w^4) = 2e-6 rad on average, and
    the departure of the index (g w)^2/2 = 2e-5 times the phase of the tilt z/(2 k w^2) = 0.3 rad where the mean index is not the local one.
    """
    x, waist, z_end = np.arange(-1024, 1024) * 5.0, 500.0, 1.0e5
    g = 2 / (K * waist**2)
    beam = np.exp(-((x / waist) ** 2))
    exact = beam * np.exp(-1j * z_end * np.sqrt(0.99 * K**2 - K * g))
    gaps = []
    for n in (26, 51, 201):
        z = np.linspace(0, z_end, n)
        r = ps.multiple_screens(x, z, np.tile(density(0.01 + (g * x) ** 2), (n, 1)), F, field=beam)
        gaps.append(np.abs(r.field_v_m - exact).max())
    assert gaps[2] < 1e-5
    assert gaps[0] / gaps[1] == pytest.approx(4, rel=0.05)  # second order, while the steps are the larger error
    assert r.edge_loss < 1e-6


def test_thin_screen_is_the_limit_of_a_thin_layer():
    """Phase r_e lambda N, with the classical electron radius of CODATA."""
    x = np.arange(1024) * 5.0
    ne = 1e10 * (1 + 0.5 * np.cos(2 * np.pi * x / 1280))
    assert np.allclose(ps.screen_phase_rad(ne * 100, F), 2.8179403205e-15 * C / F * ne * 100, rtol=1e-9)
    layer = ps.multiple_screens(x, [0, 100], np.stack([ne, ne]), F, params=PERIODIC)
    thin = ps.thin_screen(x, ps.screen_phase_rad(ne * 100, F), F, 100.0, params=PERIODIC)
    # left out: X/4 = 2e-4 of the phase 0.028 rad, and diffraction inside 100 m, (p^2 z/2k) = 2e-3 of the 0.014 rad that vary
    assert np.allclose(layer.field_v_m, thin.field_v_m, atol=4e-5)


def test_edges_absorb():
    """A beam that leaves the window: what comes back is compared with free space, where nothing is left."""
    x, angle = np.arange(4096) * 5.0, np.radians(15)
    beam = np.exp(-(((x - 10000) / 800) ** 2) - 1j * K * np.sin(angle) * x)
    with pytest.warns(AccuracyWarning, match="edges"):
        r = ps.thin_screen(x, 0.0, F, 9.0e4, field=beam)
    assert r.edge_loss == pytest.approx(1.0, abs=1e-6)
    assert np.abs(r.field_v_m).max() < 1e-3
    assert ps.thin_screen(x, 0.0, F, 1.0e4, field=beam).edge_loss < 1e-6


def test_magnetic_field():
    """Plane wave going up and to positive x: H = k x E/(k Z0)."""
    x, kx = np.arange(512) * 5.0, 2 * np.pi * 40 / (512 * 5.0)
    r = ps.thin_screen(x, 0.0, F, 0.0, field=np.exp(-1j * kx * x), params=PERIODIC)
    w = r.wave_field(200.0, 45.0)
    assert w.z_km[0] == 200.0
    assert w.azimuth_deg == 45.0
    assert np.allclose(w.h_a_m[:, 0] / w.e_v_m[:, 1], -np.sqrt(1 - (kx / K) ** 2) / Z0_OHM)
    assert np.allclose(w.h_a_m[:, 2] / w.e_v_m[:, 1], kx / K / Z0_OHM)


def test_warnings():
    x = np.arange(1024) * 5.0
    with pytest.warns(AccuracyWarning, match="too coarse"), pytest.warns(AccuracyWarning, match="beyond"):
        ps.thin_screen(x, 40 * np.cos(2 * np.pi * x / 160), F, 0.0, params=PERIODIC)
    ne = density(0.2) * (1 + 0.9 * np.cos(2 * np.pi * x / 5120))
    with pytest.warns(ValidityWarning, match="refractive index"):
        ps.multiple_screens(x, [0, 1.0], np.stack([ne, ne]), F, params=PERIODIC)
    with pytest.warns(AccuracyWarning, match="edges"):
        ps.thin_screen(x, 0.0, F, 1e3)


@pytest.mark.parametrize("x_mean", [0.3, 0.9, 0.9999])
def test_reflection_warns(x_mean):
    """Uniform medium between free space: the wave would lose much of its power, by the slab formula, and the method keeps all."""
    x = np.arange(256) * 20.0
    with pytest.warns(ValidityWarning, match="reflected"):
        ps.multiple_screens(x, [0, 1e3, 2e3], np.full((3, 256), density(x_mean)), F, params=PERIODIC)


def test_steep_smooth_profile_warns_and_a_gentle_one_does_not():
    """The estimate against the layer solver: X rises to 0.8 and falls over 4 m, then over 4 km."""
    x = np.arange(256) * 20.0
    for scale, reflects in ((4.0, True), (4000.0, False)):
        z = np.linspace(0, scale, 81)
        profile = density(0.8 * np.sin(np.pi * z / scale) ** 2)
        power = float(reflection_transmission(z, profile, F, incidence_deg=0.0).reflected_power)
        estimate = ps._reflected_power(profile[:, None] * np.ones(256), z, ps._Beam(x, np.ones(256), F, PERIODIC))
        assert estimate == pytest.approx(power, rel=0.5, abs=1e-6)
        assert (power > 0.01) == reflects
        if reflects:
            with pytest.warns(ValidityWarning, match="reflected"):
                ps.multiple_screens(x, z, profile[:, None] * np.ones(256), F, params=PERIODIC)
        else:
            ps.multiple_screens(x, z, profile[:, None] * np.ones(256), F, params=PERIODIC)


def test_strong_focusing_has_the_documented_error():
    """Reference: coupled plane waves of the forward Helmholtz equation in a medium with X = 0.05 (1 + 0.3 cos(p x))."""
    f, x, p, m = 50e6, np.arange(600) * 2.0, 2 * np.pi / 600, np.arange(-40, 41)
    k2 = (2 * np.pi * f / C) ** 2
    h = np.diag(k2 * 0.95 - (m * p) ** 2) - k2 * 0.05 * 0.15 * (np.eye(81, k=1) + np.eye(81, k=-1))
    square, v = np.linalg.eigh(h)
    exact = np.abs(np.exp(1j * np.outer(x, m * p)) @ (v @ (np.exp(-3000j * np.sqrt(square)) * v[40]))) ** 2
    ne = density_from_plasma_frequency_m3(f * np.sqrt(0.05 * (1 + 0.3 * np.cos(p * x))))
    for n in (101, 401):
        u = ps.multiple_screens(x, np.linspace(0, 3000, n), np.tile(ne, (n, 1)), f, params=PERIODIC).field_v_m
        assert np.abs(np.abs(u) ** 2 - exact).max() == pytest.approx(0.11, abs=0.005)
    assert exact.max() == pytest.approx(5.9, abs=0.06)


def test_steep_waves_die_out():
    """A field finer than a wavelength does not propagate; its power is accounted for."""
    x = np.arange(1024) * 2.0
    with pytest.warns(AccuracyWarning):
        r = ps.thin_screen(x, 0.0, F, 100.0, field=1 + np.cos(2 * np.pi * x / 8), params=PERIODIC)
    assert np.allclose(r.field_v_m, np.exp(-1j * K * 100), atol=1e-12)
    assert r.evanescent_loss == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"x_m": np.arange(4.0)}, GridError),
        ({"x_m": np.arange(64.0) ** 2}, GridError),
        ({"field": np.zeros(64)}, InputError),
        ({"freq_hz": -1.0}, InputError),
        ({"z_m": [0.0, 0.0]}, GridError),
        ({"ne_m3": np.full((2, 64), 2e13)}, InputError),
        ({"ne_m3": np.zeros((3, 64))}, InputError),
        ({"params": load_parameters(overrides={"phase_screen.edge_fraction": 0.5})}, InputError),
    ],
)
def test_bad_input(change, error):
    with pytest.raises(error):
        ps.multiple_screens(**({"x_m": np.arange(64.0), "z_m": [0.0, 1.0], "ne_m3": np.zeros((2, 64)), "freq_hz": F} | change))


def test_bad_screen():
    with pytest.raises(InputError, match="phase_rad"):
        ps.thin_screen(np.arange(64.0), np.zeros(3), F, 1.0)
    with pytest.raises(InputError, match="distance_m"):
        ps.thin_screen(np.arange(64.0), 0.0, F, -1.0)
