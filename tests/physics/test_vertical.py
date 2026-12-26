# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical sounding without a field: closed forms, quadrature written here, several layers, tabulated profiles, settings."""

from dataclasses import dataclass, field

import mpmath
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from skymamba.contracts import MediumState, Mode, RayStatus
from skymamba.errors import ConfigError, InputError, MissingInputError
from skymamba.ionosphere.analytic import EpsteinLayer, LayeredMedium, ParabolicLayer, UniformMedium
from skymamba.parameters import default_parameters
from skymamba.raytrace.vertical import ionogram, layer_peaks, reflection_height_km, virtual_height_km
from skymamba.units import density_from_plasma_frequency_m3, plasma_frequency_hz

from .closed_forms import parabolic_virtual_height_km

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}


def density(fp_hz):
    return float(density_from_plasma_frequency_m3(fp_hz))


@dataclass(frozen=True)
class LinearLayer(LayeredMedium):
    base_km: float = 100.0
    slope_m3_km: float = 1.0e10

    def profile(self, alt_km):
        inside = alt_km > self.base_km
        return np.where(inside, self.slope_m3_km * (alt_km - self.base_km), 0.0), np.where(inside, self.slope_m3_km, 0.0)


@dataclass(frozen=True)
class Sum(LayeredMedium):
    layers: tuple = ()

    def profile(self, alt_km):
        parts = [m.profile(alt_km) for m in self.layers]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)


@dataclass(frozen=True)
class Table(LayeredMedium):
    """Density given at nodes, cubic (PCHIP) between them, free space below."""

    nodes_km: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ne_m3: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def profile(self, alt_km):
        p = PchipInterpolator(self.nodes_km, self.ne_m3)
        inside = alt_km >= self.nodes_km[0]
        return np.where(inside, p(alt_km), 0.0), np.where(inside, p(alt_km, 1), 0.0)


E_LAYER = ParabolicLayer(peak_ne_m3=density(3e6), peak_km=110.0, half_thickness_km=20.0)
F_LAYER = ParabolicLayer(peak_ne_m3=density(8e6), peak_km=300.0, half_thickness_km=100.0)
LOW_F_LAYER = ParabolicLayer(
    peak_ne_m3=density(8e6), peak_km=300.0, half_thickness_km=185.0
)  # base at 115 km, inside the E layer


def crossing_parabola(freq_hz, critical_hz, half_thickness_km):
    """Extra delay of a wave that passes a whole parabola: int dh/n - 2 ym, with int du/sqrt(1 - k^2 (1 - u^2)) = 2 asinh(k/s)/k."""
    k = critical_hz / freq_hz
    return 2.0 * half_thickness_km * (np.arcsinh(k / np.sqrt(1.0 - k * k)) / k - 1.0)


# ---------------------------------------------------------------- closed forms


@pytest.mark.parametrize("mode", [Mode.ISOTROPIC])
def test_parabolic_layer(mode):
    fc = float(plasma_frequency_hz(1e12))
    f = fc * np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999])
    h = virtual_height_km(ParabolicLayer(), f, mode=mode, **SITE)
    np.testing.assert_allclose(h, parabolic_virtual_height_km(f, fc, 200.0, 100.0), rtol=0, atol=1e-5)  # asked: 1e-3


def test_parabolic_reflection_height():
    fc = float(plasma_frequency_hz(1e12))
    for r in (0.2, 0.6, 0.99):
        h = reflection_height_km(ParabolicLayer(), r * fc, **SITE)
        assert h == pytest.approx(300.0 - 100.0 * np.sqrt(1.0 - r * r), abs=1e-9)


def test_linear_layer():
    """n^2 = 1 - (h - h0)/L with L the depth of reflection, so h' = h0 + 2 L."""
    f = np.array([2e6, 5e6, 9e6])
    depth = density_from_plasma_frequency_m3(f) / 1e10
    np.testing.assert_allclose(virtual_height_km(LinearLayer(), f, **SITE), 100.0 + 2.0 * depth, rtol=0, atol=1e-6)
    assert reflection_height_km(LinearLayer(), 5e6, **SITE) == pytest.approx(100.0 + depth[1], abs=1e-9)


# ---------------------------------------------------------------- several layers


def test_separate_e_and_f_layers_exactly():
    medium = Sum(layers=(E_LAYER, F_LAYER))
    low, high = 3e6 * np.array([0.5, 0.99]), 3e6 * np.array([1.0001, 1.01, 1.5, 2.5])
    np.testing.assert_allclose(
        virtual_height_km(medium, low, **SITE), parabolic_virtual_height_km(low, 3e6, 90.0, 20.0), rtol=0, atol=1e-5
    )
    expected = parabolic_virtual_height_km(high, 8e6, 200.0, 100.0) + crossing_parabola(high, 3e6, 20.0)
    np.testing.assert_allclose(virtual_height_km(medium, high, **SITE), expected, rtol=0, atol=1e-5)
    retardation = virtual_height_km(medium, high, **SITE) - virtual_height_km(F_LAYER, high, **SITE)
    assert np.all(np.diff(retardation) < 0)
    assert retardation[0] > 60.0  # the cusp just above foE


def mp_virtual_height(freq_hz):
    """h' in the overlapping E and F parabolas with 30 digits: root of n^2 and Gauss-Legendre quadrature by mpmath."""
    with mpmath.workdps(30):

        def n2(h):
            e = max(0, 1 - ((h - 110) / mpmath.mpf(20)) ** 2) * (mpmath.mpf(3e6) / freq_hz) ** 2
            f = max(0, 1 - ((h - 300) / mpmath.mpf(185)) ** 2) * (mpmath.mpf(8e6) / freq_hz) ** 2
            return 1 - e - f

        rising = (90, 110) if freq_hz < 3.0e6 else (131, 300)
        top = mpmath.findroot(n2, rising, solver="anderson", tol=1e-40)
        cuts = [h for h in (0, 90, 100, 108, 112, 115, 120, 130) if h < top]
        t = [mpmath.sqrt(top - h) for h in cuts][::-1]
        return float(mpmath.quad(lambda s: 2 * s / mpmath.sqrt(n2(top - s * s)), [0, *t], method="gauss-legendre"))


@pytest.mark.parametrize("freq_hz", [2.5e6, 3.3e6, 4e6, 6e6, 7.9e6])
def test_overlapping_layers_against_mpmath(freq_hz):
    medium = Sum(layers=(E_LAYER, LOW_F_LAYER))
    assert virtual_height_km(medium, freq_hz, **SITE) == pytest.approx(mp_virtual_height(freq_hz), abs=1e-5)


@pytest.mark.parametrize("scale", [0.05, 0.3, 1.0])
@pytest.mark.parametrize("peak_km", [105.0, 104.957, 105.0333])
def test_thin_sporadic_e_is_not_jumped(scale, peak_km):
    es = EpsteinLayer(peak_ne_m3=density(4e6), peak_km=peak_km, scale_km=scale)
    medium = Sum(layers=(es, F_LAYER))
    below, above = 3.999e6, 4.001e6
    true = peak_km - scale * np.arccosh(4e6 / below)  # sech^2 = (f/fc)^2
    assert reflection_height_km(medium, below, **SITE) == pytest.approx(true, abs=1e-6)
    assert reflection_height_km(medium, above, **SITE) == pytest.approx(300 - 100 * np.sqrt(1 - (above / 8e6) ** 2), abs=1e-6)


def test_critical_frequencies():
    peaks = layer_peaks(Sum(layers=(E_LAYER, F_LAYER)), **SITE)
    np.testing.assert_allclose(peaks.critical_hz, [3e6, 8e6], rtol=1e-12)
    np.testing.assert_allclose(peaks.alt_km, [110.0, 300.0], atol=1e-5)
    hidden = ParabolicLayer(peak_ne_m3=density(2e6), peak_km=150.0, half_thickness_km=10.0)
    assert layer_peaks(Sum(layers=(E_LAYER, hidden, F_LAYER)), **SITE).alt_km.size == 2
    gram = ionogram(Sum(layers=(E_LAYER, F_LAYER)), [2.99999e6, 3.00001e6, 7.99999e6, 8.00001e6], modes=[Mode.ISOTROPIC], **SITE)
    assert list(gram.status[0]) == [RayStatus.REFLECTED] * 3 + [RayStatus.PENETRATED]
    assert gram.reflection_height_km[0, 0] < 110.0 < 200.0 < gram.reflection_height_km[0, 1]
    assert np.isnan(gram.virtual_height_km[0, 3])


# ---------------------------------------------------------------- tabulated profiles


@pytest.mark.parametrize("step_km", [10.0, 2.0, 0.5])
def test_turning_point_on_a_node_is_nothing_special(step_km):
    """The delay just below, at and just above the plasma frequency of a node changes smoothly (old tracer: 14,000 km at the node)."""
    alt = np.arange(200.0, 300.1, step_km)
    medium = Table(nodes_km=alt, ne_m3=ParabolicLayer().profile(alt)[0], top_km=300.0)
    node = int(np.searchsorted(alt, 240.0))
    fp = float(plasma_frequency_hz(medium.ne_m3[node]))
    assert reflection_height_km(medium, fp, **SITE) == pytest.approx(240.0, abs=1e-9)
    around = virtual_height_km(medium, fp * (1.0 + np.array([-1e-6, 0.0, 1e-6])), **SITE)
    assert np.all(np.abs(np.diff(around)) < 1e-3)
    exact = parabolic_virtual_height_km(fp, float(plasma_frequency_hz(1e12)), 200.0, 100.0)
    # PCHIP follows a parabola to second order in the step near the base, so the medium itself limits the comparison
    assert around[1] == pytest.approx(exact, abs=0.02 * step_km**1.5)


def test_scan_does_not_decide_the_answer():
    f = np.linspace(1e6, 8.9e6, 40)
    a, b = (virtual_height_km(ParabolicLayer(), f, scan_step_km=s, **SITE) for s in (0.1, 0.73))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


# ---------------------------------------------------------------- results, settings and errors


def test_status_and_shapes():
    gram = ionogram(UniformMedium(), [5e6], modes=[Mode.ISOTROPIC], **SITE)
    assert gram.status[0, 0] is RayStatus.PENETRATED
    assert gram.virtual_height_km.shape == gram.reflection_height_km.shape == gram.status.shape == (1, 1)
    assert virtual_height_km(ParabolicLayer(), np.full((2, 3), 4e6), **SITE).shape == (2, 3)
    assert virtual_height_km(ParabolicLayer(), 4e6, **SITE).shape == ()
    assert virtual_height_km(ParabolicLayer(), [], **SITE).shape == (0,)
    assert np.isnan(reflection_height_km(ParabolicLayer(), 20e6, **SITE))
    assert gram.meta["parameters"] == default_parameters().fingerprint()


class Nowhere:
    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        nan = np.full(np.shape(alt_km), np.nan)
        return MediumState(ne_m3=nan, grad_ne_m3_km=np.full((*nan.shape, 3), np.nan), dne_dt_m3_s=nan)


def test_site_outside_the_medium():
    gram = ionogram(Nowhere(), [5e6], modes=[Mode.ISOTROPIC], **SITE)
    assert gram.status[0, 0] is RayStatus.LEFT_GRID
    assert np.isnan(gram.virtual_height_km[0, 0])
    assert layer_peaks(Nowhere(), **SITE).alt_km.size == 0


def test_arguments_win_over_params_and_params_over_defaults():
    es = Sum(layers=(ParabolicLayer(peak_ne_m3=density(4e6), peak_km=105.45, half_thickness_km=0.02),))  # declares nothing
    coarse = default_parameters().with_overrides({"vertical.scan_step_km": 1.0})
    assert reflection_height_km(es, 3e6, params=coarse, scan_step_km=0.01, **SITE) == pytest.approx(
        105.45 - 0.02 * np.sqrt(1 - 9 / 16), abs=1e-6
    )
    assert np.isnan(reflection_height_km(es, 3e6, params=coarse, **SITE))
    gram = ionogram(es, [3e6], modes=[Mode.ISOTROPIC], params=coarse, tol_km=1e-5, **SITE)
    assert (gram.meta["settings"]["scan_step_km"], gram.meta["settings"]["tol_km"]) == (1.0, 1e-5)
    assert gram.meta["parameters"] == coarse.fingerprint()


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: virtual_height_km(ParabolicLayer(), -1.0, **SITE), InputError),
        (lambda: virtual_height_km("medium", 5e6, **SITE), InputError),
        (lambda: virtual_height_km(ParabolicLayer(), 5e6, lat_deg=91.0, lon_deg=0.0), InputError),
        (lambda: virtual_height_km(ParabolicLayer(), 5e6, mode=Mode.O, **SITE), MissingInputError),
        (lambda: virtual_height_km(ParabolicLayer(), 5e6, tol_km=0.0, **SITE), ConfigError),
        (lambda: ionogram(ParabolicLayer(), [[5e6]], **SITE), InputError),
        (lambda: ionogram(ParabolicLayer(), [5e6], modes=[], **SITE), InputError),
    ],
)
def test_bad_input(call, error):
    with pytest.raises(error):
        call()
