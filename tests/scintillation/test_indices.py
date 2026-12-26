# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Indices against closed forms: two waves, Gaussian noise, sinusoidal phases, random fields with a known correlation."""

import numpy as np
import pytest

from skymamba.errors import AccuracyWarning, GridError, InputError, ValidityWarning
from skymamba.scintillation import indices
from skymamba.scintillation.drift import frozen_flow, trace_speed_m_s


def noise(seed, n, amplitude):
    """Real periodic noise with the power ``amplitude(f)**2`` for each cycle per sample."""
    white = np.random.default_rng(seed).standard_normal(n)
    return np.fft.irfft(np.fft.rfft(white) * amplitude(np.fft.rfftfreq(n)), n)


@pytest.mark.parametrize("a", [0.01, 0.3, 1.0])
def test_s4_of_two_waves(a):
    """|1 + a exp(i q x)|^2 has the mean 1 + a^2 and the variance 2 a^2."""
    u = 3.0 * (1 + a * np.exp(2j * np.pi * 7 * np.arange(700) / 700))
    assert indices.s4_index(u) == pytest.approx(np.sqrt(2) * a / (1 + a * a), rel=1e-12)


def test_s4_of_saturated_scatter_is_one():
    """Complex Gaussian noise: exponential intensity. S4^2 has the standard deviation sqrt(8/n), from the moments n! of that law."""
    n = 100_000
    rng = np.random.default_rng(0)
    u = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    assert indices.s4_index(u) ** 2 == pytest.approx(1.0, abs=3.5 * np.sqrt(8 / n))
    assert indices.s4_index(np.exp(1j * rng.standard_normal(n))) < 1e-14


def test_sigma_phi_without_detrending():
    """A sinusoidal phase of 20 rad, many turns: 20/sqrt(2)."""
    phase = 20 * np.sin(2 * np.pi * 5 * np.arange(4000) / 4000)
    assert indices.sigma_phi_rad(2 * np.exp(1j * phase), 0.1, cutoff=None) == pytest.approx(20 / np.sqrt(2), rel=1e-12)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
def test_detrending_filter_has_the_documented_gain(ratio):
    """1/(1 + (fc/f)^6), one half at the cut-off; the ends of the filter last about one period of 200, which sets the tolerance."""
    dt, cutoff = 0.02, 0.1
    t = np.arange(100_000) * dt
    u = np.exp(1j * np.sin(2 * np.pi * ratio * cutoff * t))
    expected = np.sqrt(0.5) / (1 + ratio**-6.0)
    assert indices.sigma_phi_rad(u, dt, cutoff=cutoff) == pytest.approx(expected, rel=0.01)


def test_detrending_removes_a_trend():
    t = np.arange(20_000) * 0.02
    u = np.exp(1j * (0.2 * np.sin(2 * np.pi * t) + 3.0 * t + 30 * np.sin(2 * np.pi * t / 400)))
    assert indices.sigma_phi_rad(u, 0.02, cutoff=0.1) == pytest.approx(0.2 / np.sqrt(2), rel=0.005)
    assert indices.sigma_phi_rad(u, 0.02, cutoff=None) > 100


def test_phase_warnings():
    with pytest.warns(AccuracyWarning, match="between neighbours"):
        indices.sigma_phi_rad(np.exp(2.5j * np.arange(20)), 1.0, cutoff=None)
    with pytest.warns(AccuracyWarning, match="periods"):
        indices.sigma_phi_rad(np.exp(0.1j * np.sin(np.arange(200))), 1.0, cutoff=0.01)


def test_decorrelation_of_a_sinusoid():
    """The autocorrelation is cos(q s): it reaches the level at arccos(level)/q. The ends of a series of length L, where no whole
    period fits, add about 1/(q L) = 8e-4; interpolation is off by (q dx)^2/8 = 5e-5."""
    x = np.arange(60000) * 0.5
    q = 2 * np.pi / 150
    for level in (0.5, np.exp(-1)):
        assert indices.decorrelation_length(5 + np.cos(q * x), 0.5, level=level) == pytest.approx(np.arccos(level) / q, rel=2e-3)


def test_decorrelation_of_a_strong_random_screen():
    """exp(i phi) with <phi^2> = s^2 and the correlation rho = exp(-r^2/l^2): the field has the correlation
    (exp(-s^2 (1 - rho)) - exp(-s^2))/(1 - exp(-s^2))."""
    n, scale, s2 = 2**14, 40.0, 4.0
    lengths = []
    for seed in range(60):
        g = noise(seed, n, lambda f: np.sqrt(np.sqrt(np.pi) * scale) * np.exp(-((np.pi * f * scale) ** 2) / 2))
        lengths.append(indices.decorrelation_length(np.exp(1j * np.sqrt(s2) * g), 2.0))
    wanted = np.exp(-1) * (1 - np.exp(-s2)) + np.exp(-s2)
    expected = 2.0 * scale * np.sqrt(-np.log(1 + np.log(wanted) / s2))
    error = np.std(lengths, ddof=1) / np.sqrt(60)
    assert error < 0.01 * expected
    assert abs(np.mean(lengths) - expected) < 3.5 * error


def test_no_decorrelation():
    with pytest.warns(ValidityWarning, match="constant"):
        assert np.isnan(indices.decorrelation_length(np.full(100, 3.0), 1.0))
    with pytest.warns(
        AccuracyWarning, match="decorrelation lengths long"
    ):  # a trend: (1 - s)^2 - 3 s^2 = 0.5 at s = (sqrt(2) - 1)/2
        assert indices.decorrelation_length(np.arange(1000.0), 1.0, level=0.5) == pytest.approx(500 * (np.sqrt(2) - 1), rel=2e-3)


def test_spectrum_has_the_variance_and_the_line():
    """Weak sinusoid: S4^2 in the lines around its frequency."""
    x = np.arange(4000) * 0.25
    u = np.sqrt(1 + 0.1 * np.cos(2 * np.pi * 0.05 * x))
    spectrum = indices.intensity_spectrum(u, 0.25)
    step = spectrum.frequency[1] - spectrum.frequency[0]
    assert spectrum.power.sum() * step == pytest.approx(indices.s4_index(u) ** 2, rel=1e-6)
    assert spectrum.frequency[np.argmax(spectrum.power)] == pytest.approx(0.05)


@pytest.mark.parametrize("p", [1.5, 3.0])
def test_slope_and_its_standard_error(p):
    """Noise with f^-p: no bias over 300 seeds, and the standard error stated is the scatter found (which has 4 % of its own)."""
    fits = []
    for seed in range(300):
        g = noise(seed, 8192, lambda f: np.concatenate([[0], f[1:] ** (-p / 2)]))
        spectrum = indices.intensity_spectrum(np.sqrt(1 + 1e-3 * g / g.std()), 0.5)
        fits.append(spectrum.slope(0.02, 0.4))
    found, stated = np.array([f.index for f in fits]), np.array([f.standard_error for f in fits])
    assert abs(found.mean() - p) < 3.5 * found.std() / np.sqrt(300)
    assert stated.mean() == pytest.approx(found.std(), rel=0.15)
    assert fits[0].lines == pytest.approx(0.38 * 4096, abs=2)


def test_interior():
    assert indices.interior(100, 0.5, 5.0) == slice(10, 90)
    assert indices.interior(100, 0.1, 0.3) == slice(3, 97)
    with pytest.raises(GridError):
        indices.interior(100, 0.5, 24.0)


def test_frozen_flow():
    """The receiver at x0 sees the pattern of x0 - v t."""
    x = 100.0 + np.arange(50) * 2.0
    for speed, start in ((40.0, x[-1]), (-40.0, x[0])):
        t, u = frozen_flow(x, np.exp(0.01j * x), speed)
        assert np.allclose(t, np.arange(50) * 0.05)
        assert np.allclose(u, np.exp(0.01j * (start - speed * t)))


@pytest.mark.parametrize(
    "call",
    [
        lambda: indices.s4_index(np.zeros(20)),
        lambda: indices.s4_index(np.full(20, np.nan)),
        lambda: indices.s4_index(np.ones(3)),
        lambda: indices.sigma_phi_rad(np.zeros(20), 1.0, cutoff=None),
        lambda: indices.sigma_phi_rad(np.ones(20), 0.0, cutoff=None),
        lambda: indices.sigma_phi_rad(np.ones(20), 1.0, cutoff=0.6),
        lambda: indices.decorrelation_length(np.arange(20.0), 1.0, level=1.0),
        lambda: indices.intensity_spectrum(np.zeros(20), 1.0),
        lambda: indices.intensity_spectrum(np.arange(20.0), 1.0).slope(0.1, 0.12),
        lambda: indices.interior(100, 1.0, -1.0),
        lambda: frozen_flow([0.0, 1.0], [1.0], 5.0),
        lambda: frozen_flow([0.0, 1.0, 3.0], np.ones(3), 5.0),
        lambda: frozen_flow([0.0, 1.0], np.ones(2), 0.0),
        lambda: trace_speed_m_s(100.0, 90.0, 0.0),
    ],
)
def test_bad_input(call):
    with pytest.raises(InputError):
        call()
