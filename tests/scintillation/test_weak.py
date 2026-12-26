# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Weak-scatter S4 against numerical integrals, against random screens, and against the exact fourth moment of a thin screen."""

import mpmath
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma

from skymamba.errors import InputError, ValidityWarning
from skymamba.fullwave.phase_screen import thin_screen
from skymamba.ionosphere.structures.irregularity import PowerLawSpectrum
from skymamba.parameters import load_parameters
from skymamba.scintillation.indices import s4_index
from skymamba.scintillation.weak import PhaseSpectrum, fresnel_scale_km, weak_scatter_s4, weak_scatter_s4_power_law

C_KM_S = 299792.458
F = 1.0e8
ANY = load_parameters(overrides={"scintillation.max_weak_s4": 1e9, "phase_screen.edge_fraction": 0.0})


def turn(z_km):
    """z/2k, km^2."""
    return z_km * C_KM_S / (4 * np.pi * F)


@pytest.mark.parametrize("p", [1.5, 2.25, 3.25, 4.5])
@pytest.mark.parametrize(("outer", "inner", "z"), [(10.0, 0.8, 330.0), (100.0, 0.5, 20.0), (5.0, 2.0, 1.0), (3.0, 1.0, 1e5)])
def test_filtered_integral(p, outer, inner, z):
    """The integral as it stands, half a turn of sin^2 at a time, normalised by an integral of its own."""
    k0, ki, a = 2 * np.pi / outer, 2 * np.pi / inner, turn(z)

    def shape(k):
        return (k0**2 + k**2) ** (-p / 2) * np.exp(-((k / ki) ** 2))

    top = 6.0 * ki
    zeros = np.sqrt(np.arange(0, a * top**2 / np.pi + 1) * np.pi / a)
    zeros = np.unique(np.concatenate([zeros[zeros < top], [k0, 3 * k0, 10 * k0, ki, top]]).clip(0, top))
    x, w = np.polynomial.legendre.leggauss(40)
    middle, half = 0.5 * (zeros[1:] + zeros[:-1]), 0.5 * np.diff(zeros)
    k = middle[:, None] + half[:, None] * x
    top_part = np.sum(half[:, None] * w * shape(k) * np.sin(a * k**2) ** 2)
    area = np.sum(half[:, None] * w * shape(k))
    got = weak_scatter_s4(PhaseSpectrum(0.7, outer, inner, p), F, z, params=ANY)
    assert got == pytest.approx(0.7 * np.sqrt(4 * top_part / area), rel=1e-9)


@pytest.mark.parametrize("p", [1.2, 2.5, 3.0, 3.00003, 4.7])
@pytest.mark.parametrize("inner", [0.0, 0.8])
def test_power_law_closed_form(p, inner):
    """Direct integral over k with mpmath: up to t = a k^2 = 2 pi m, then for no inner scale the mean of sin^2 plus its last terms."""
    a, m = turn(330.0), 40
    b = (inner / (2 * np.pi)) ** 2 / a
    s = (1 - p) / 2

    def f(t):
        return t ** (s - 1) * mpmath.sin(t) ** 2 * mpmath.exp(-b * t)

    ends = [0.1, 1] + [mpmath.pi * j for j in range(1, 2 * m + 1)]
    value = mpmath.quad(lambda y: 8 * y**7 * f(y**8), [0, mpmath.mpf(0.1) ** 0.125]) + mpmath.quad(f, ends)  # t^(-0.85) at 0
    if inner == 0:
        big = 2 * mpmath.pi * m
        value += -(big**s) / (2 * s) - mpmath.quad(
            lambda y: mpmath.re(mpmath.j / 4 * (big + 0.5j * y) ** (s - 1) * mpmath.exp(-y)), [0, 5, 40]
        )
    else:
        assert mpmath.exp(-b * 2 * mpmath.pi * m) < 1e-4
        value += mpmath.quad(f, [mpmath.pi * j for j in range(2 * m, 5 * m)])
    expected = np.sqrt(4 * 0.02 * a ** ((p - 1) / 2) * float(value))
    assert weak_scatter_s4_power_law(0.02, p, F, 330.0, inner_km=inner, params=ANY) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("p", [2.0, 4.0])
def test_large_outer_scale_gives_the_power_law(p):
    """Waves longer than the outer scale are missing. They carry k^(4 - p) dk up to k0, which gives the order 5 - p in k0; the bend of the
    spectrum beside k0 gives the order 2. The smaller one counts, and it is seen alone if the two are well apart."""
    off = []
    for outer in (200.0, 800.0):
        spectrum = PhaseSpectrum(1.0, outer, 0.5, p)
        law = weak_scatter_s4_power_law(spectrum.strength, p, F, 330.0, inner_km=0.5, params=ANY)
        off.append(1 - weak_scatter_s4(spectrum, F, 330.0, params=ANY) / law)
    assert 0 < off[1] < 1e-2
    assert np.log(off[0] / off[1]) / np.log(4) == pytest.approx(min(5 - p, 2), abs=0.05)


def test_growth_with_distance_and_frequency():
    """S4 ~ z^((p - 1)/4), and f^-((p + 3)/4) for the same irregularities, where the phase goes as 1/f."""
    s4 = [weak_scatter_s4_power_law(1e-3 / r**2, 3.2, r * F, d * 300.0) for r, d in ((1, 1), (1, 2), (2, 1))]
    assert s4[1] / s4[0] == pytest.approx(2**0.55, rel=1e-12)
    assert s4[2] / s4[0] == pytest.approx(2**-1.55, rel=1e-12)


def test_spectrum_is_normalised():
    """Integral of the power; and, without an inner scale, the closed form k0^(1-p) sqrt(pi) Gamma((p-1)/2)/Gamma(p/2)."""
    s = PhaseSpectrum(0.7, 10.0, 0.8, 3.25)
    assert 2 * quad(s.power, 0, 60, points=[0.5, 2, 8], epsabs=1e-13, limit=200)[0] == pytest.approx(0.49, rel=1e-9)
    s = PhaseSpectrum(1.0, 10.0, 1e-4, 4.0)
    area = (2 * np.pi / 10) ** -3 * np.sqrt(np.pi) * gamma(1.5) / gamma(2.0)
    assert s.strength == pytest.approx(1 / area, rel=1e-9)


def test_phase_of_a_layer():
    """Without an inner scale the column has the variance 2 pi L s^2 A/B: A as above, B = 2 pi k0^(2-p)/(p-2). Phase r_e lambda N."""
    p, k0, thickness = 4.0, 2 * np.pi / 10, 60.0
    a, b = k0 ** (1 - p) * np.sqrt(np.pi) * gamma(1.5) / gamma(2.0), 2 * np.pi * k0 ** (2 - p) / (p - 2)
    column = 1e10 * np.sqrt(2 * np.pi * thickness * a / b) * 1e3
    made = PhaseSpectrum.of_layer(PowerLawSpectrum(outer_km=10.0, inner_km=1e-3, index=3.0, max_cells=1e9), 1e10, thickness, F)
    # an inner scale of 1e-3 km leaves out about (1e-4)^2 of the variance in the plane
    assert made.rms_rad == pytest.approx(2.8179403205e-15 * C_KM_S * 1e3 / F * column, rel=1e-6)
    assert (made.index, made.outer_km, made.inner_km) == (4.0, 10.0, 1e-3)


def test_layer_is_the_mean_over_its_slabs():
    s = PhaseSpectrum(0.2, 10.0, 0.8, 3.25)
    slabs = [weak_scatter_s4(s, F, z) ** 2 for z in 300 + 60 * (np.arange(200) + 0.5) / 200]
    assert weak_scatter_s4(s, F, 330.0, thickness_km=60.0) ** 2 == pytest.approx(np.mean(slabs), rel=1e-6)
    assert weak_scatter_s4(s, F, 330.0, thickness_km=1e-3) == pytest.approx(weak_scatter_s4(s, F, 330.0), rel=1e-9)


def random_screens(spectrum, z_km, seeds, n=4096, length=200.0):
    """S4^2 behind random phases made here, with the periodic window of the phase-screen solver."""
    x, k = np.arange(n) * length / n, 2 * np.pi * np.fft.rfftfreq(n, length / n)
    amplitude = np.sqrt(spectrum.power(k) * 2 * np.pi / length * n)
    amplitude[0] = 0.0
    out = []
    for seed in seeds:
        phase = np.fft.irfft(np.fft.rfft(np.random.default_rng(seed).standard_normal(n)) * amplitude, n)
        out.append(s4_index(thin_screen(x * 1e3, phase, F, z_km * 1e3, params=ANY).field_v_m) ** 2)
    return np.array(out)


def exact_thin_screen_s4(spectrum, z_km, length=400.0, n=2**15):
    """S4 of any strength behind a thin Gaussian random screen, in the paraxial approximation.

    The spectrum of the intensity is the integral over r of cos(K r)/(2 pi) times < exp i[phi(r + s/2) - phi(r - s/2) - phi(s/2) +
    phi(-s/2)] > with s = K z/k. For Gaussian phases that mean is exp(-half the variance of the bracket), which holds only the correlation.
    """
    k = 2 * np.pi * np.fft.fftfreq(n, length / n)
    lines = spectrum.power(k) * 2 * np.pi / length
    lines[0] = 0.0
    lags, table = np.arange(n // 2) * length / n, np.real(np.fft.fft(lines))[: n // 2]

    def c(r):
        return np.interp(np.abs(r), lags, table, right=0.0)

    r = np.arange(-n // 4, n // 4) * length / n
    step, total = np.pi / length, 0.0
    for q in np.arange(step, 30.0, 2 * step):
        s = 2 * turn(z_km) * q
        far = 2 * (table[0] - c(s))
        if s > length / 5:
            break
        total += np.sum(np.cos(q * r) * (np.exp(-far + 2 * c(r) - c(r + s) - c(r - s)) - np.exp(-far)))
    return np.sqrt(2 * (2 * step) * total * length / n / (2 * np.pi))


def test_against_random_screens():
    """Weak: phase 0.3 rad, 400 seeds."""
    s = PhaseSpectrum(0.3, 10.0, 0.8, 3.25)
    s42 = random_screens(s, 330.0, range(400))
    error = s42.std(ddof=1) / 20
    assert error < 0.01 * s42.mean()
    assert abs(s42.mean() - weak_scatter_s4(s, F, 330.0) ** 2) < 3.5 * error


def test_error_of_the_weak_formula():
    """Against the exact fourth moment, which is itself checked with random screens (400 seeds, 0.4 % of S4^2)."""
    weak = PhaseSpectrum(0.05, 10.0, 0.8, 3.25)
    assert exact_thin_screen_s4(weak, 330.0) == pytest.approx(weak_scatter_s4(weak, F, 330.0), rel=1e-3)
    for rms, off in ((2.0, -0.010), (4.0, 0.072)):
        s = PhaseSpectrum(rms, 10.0, 0.8, 3.25)
        exact = exact_thin_screen_s4(s, 330.0)
        s42 = random_screens(s, 330.0, range(400))
        assert abs(s42.mean() - exact**2) < 3.5 * s42.std(ddof=1) / 20
        assert weak_scatter_s4(s, F, 330.0, params=ANY) / exact - 1 == pytest.approx(off, abs=0.002)
        with pytest.warns(ValidityWarning, match="not weak"):
            weak_scatter_s4(s, F, 330.0)


def test_fresnel_scale():
    assert fresnel_scale_km(C_KM_S, 400.0) == pytest.approx(20.0)


GOOD = PhaseSpectrum(0.1, 10.0, 0.8, 3.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: PhaseSpectrum(-1.0, 10.0, 0.8, 3.0),
        lambda: PhaseSpectrum(1.0, 1.0, 2.0, 3.0),
        lambda: PhaseSpectrum(1.0, 10.0, 0.8, 1.0),
        lambda: PhaseSpectrum.of_layer(PowerLawSpectrum(), 1e10, 0.0, F),
        lambda: weak_scatter_s4(GOOD, F, 0.0),
        lambda: weak_scatter_s4(GOOD, F, 300.0, thickness_km=700.0),
        lambda: weak_scatter_s4_power_law(0.1, 5.0, F, 300.0),
        lambda: weak_scatter_s4_power_law(0.1, 3.0, F, 300.0, inner_km=-1.0),
        lambda: fresnel_scale_km(np.inf, 300.0),
    ],
)
def test_bad_input(call):
    with pytest.raises(InputError):
        call()
