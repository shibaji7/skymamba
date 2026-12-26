# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical sounding where a quadrature or a scan can go wrong without a sign: fields close to the vertical, resonance, thin layers, NaN."""

import time
from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.optimize import brentq

from skymamba.contracts import MediumState, Mode, RayStatus
from skymamba.errors import ConfigError, ConvergenceError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, LayeredMedium, ParabolicLayer, UniformMedium
from skymamba.parameters import default_parameters
from skymamba.raytrace.vertical import ionogram, layer_peaks, reflection_height_km, virtual_height_km
from skymamba.units import density_from_plasma_frequency_m3, gyrofrequency_hz, plasma_frequency_hz

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}
O, X = Mode.O, Mode.X  # noqa: E741
FC = 8.0e6
PEAK = float(density_from_plasma_frequency_m3(FC))
B_T = 5.0e-5
FB = float(gyrofrequency_hz(B_T))


def field(from_vertical_deg, b_t=B_T):
    t = np.radians(from_vertical_deg)
    return (0.0, b_t * np.sin(t), -b_t * np.cos(t))


# ---------------------------------------------------------------- fields close to the vertical


def group_index_from_w(mode, w, y, theta, over=None):
    """n + f dn/df of the Appleton equation without collisions (Ratcliffe 1959, eq. 2.5.4), as a function of W = 1 - X given exactly.

    The derivative is a complex step in f at fixed density and field, W + 2i e X and Y (1 - i e), which has no truncation error. With W as
    the variable, and ``over`` = W^2 - Y^2 given exactly for the X mode, nothing cancels at X = 1 or at the reflections:
    1 - XW/(W - a + S) = W (1 + g)/(1 + W g) and 1 - XW/(W - a - S) = (W^2 - Y^2)/((1 + g)(W - a - S)), with g = Y^2 cos^2/(S + a).
    """
    e = 1e-100
    wc, yc = w + 2j * e * (1 - w), y * (1 - 1j * e)
    a, c2 = 0.5 * (yc * np.sin(theta)) ** 2, (yc * np.cos(theta)) ** 2
    s = np.sqrt(a * a + c2 * wc * wc)
    g = c2 / (s + a)
    if mode is O:
        n2 = wc * (1 + g) / (1 + wc * g)
    else:
        over = w * w - y * y if over is None else over
        n2 = (over + 2j * e * (2 * w * (1 - w) + y * y)) / ((1 + g) * (wc - a - s))
    n = np.sqrt(n2.real)
    return n + 0.5 * n2.imag / e / n


def panels(edges):
    """Nodes and weights of 40-point Gauss-Legendre rules between the edges."""
    z, w = np.polynomial.legendre.leggauss(40)
    a, b = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
    return (0.5 * (a + b) + 0.5 * (b - a) * z).ravel(), (0.5 * (b - a) * w).ravel()


def parabola_height(mode, freq_hz, theta_deg):
    """h' under the parabola from 200 to 300 km, integrated over W with cells that shrink by 2 towards W = 0 and towards the reflection."""
    y, theta, share = FB / freq_hz, np.radians(theta_deg), (FC / freq_hz) ** 2
    shrink = 2.0 ** np.arange(-100, 1)

    def height_per_w(w):
        return 100.0 / (2 * share * np.sqrt(1 - (1 - w) / share))

    if mode is O:  # W = v^2 from the base, W = 1, to the reflection, W = 0
        v, dv = panels([0.0, *shrink])
        return 200.0 + np.sum(dv * 2 * v * group_index_from_w(O, v * v, y, theta) * height_per_w(v * v))
    if y < 1:  # to X = 1 - Y
        v, dv = panels(np.sqrt(1 - y) * np.array([0.0, *shrink]))
        return 200.0 + np.sum(
            dv * 2 * v * group_index_from_w(X, y + v * v, y, theta, v * v * (2 * y + v * v)) * height_per_w(y + v * v)
        )
    total = 200.0
    for low, high in ((0.0, 1.0), (0.0, -0.5 * y)):  # both sides of X = 1
        w, dw = panels(low + (high - low) * np.array([0.0, *shrink]))
        total += np.sum(np.abs(dw) * group_index_from_w(X, w, y, theta) * height_per_w(w))
    v, dv = panels(np.sqrt(0.5 * y) * np.array([0.0, *shrink]))  # and on to X = 1 + Y
    return total + np.sum(
        dv * 2 * v * group_index_from_w(X, v * v - y, y, theta, v * v * (v * v - 2 * y)) * height_per_w(v * v - y)
    )


ANGLES_DEG = np.concatenate([np.linspace(0.05, 10.0, 60), np.logspace(-9, -1, 81)])


@pytest.mark.parametrize(
    ("mode", "freq_hz"), [(O, 7e6), (O, 3e6), (O, 1.2e6), (O, 0.8e6), (X, 1.2e6), (X, 0.8e6), (X, 3e6), (X, 7e6)]
)
def test_field_close_to_the_vertical(mode, freq_hz):
    """141 dips from 80 degrees to a billionth of a degree from vertical. The zone at X = 1 is as narrow as sin^2, and holds 58 km."""
    for angle in ANGLES_DEG:
        medium = ParabolicLayer(peak_ne_m3=PEAK, b_enu_t=field(angle))
        h = float(virtual_height_km(medium, freq_hz, mode=mode, **SITE))
        assert h == pytest.approx(parabola_height(mode, freq_hz, angle), abs=1e-5), angle


def test_zone_in_a_chapman_layer():
    """60-digit integrals of an independent checker for foF2 = 8 MHz and f = 7 MHz (O), 1.2 MHz (X)."""
    for angle, o_km, x_km in (
        (1.0, 336.678763911, 318.444338659),
        (0.1, 336.695253755, 319.293383677),
        (0.01, 336.695494777, 319.308594852),
    ):
        medium = ChapmanLayer(peak_ne_m3=PEAK, b_enu_t=field(angle))
        assert virtual_height_km(medium, 7e6, mode=O, **SITE) == pytest.approx(o_km, abs=1e-5)
        assert virtual_height_km(medium, 1.2e6, mode=X, **SITE) == pytest.approx(x_km, abs=1e-5)


@dataclass(frozen=True)
class Turning:
    """A layer in a field whose angle to the vertical grows with height from zero at 215 km."""

    layer: LayeredMedium

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        t = 1e-3 * np.abs(np.asarray(alt_km) - 215.0)
        b = B_T * np.stack([0 * t, np.sin(t), -np.cos(t)], axis=-1)
        return MediumState(m.ne_m3, m.grad_ne_m3_km, m.dne_dt_m3_s, None, b)


def test_vertical_field_at_one_height_only():
    """The field direction counts at X = 1; passing through the vertical elsewhere changes nothing."""
    f = 7e6
    top = 300 - 100 * np.sqrt(1 - (f / FC) ** 2)
    v, dv = panels(np.sqrt(top - 200) * np.array([0.0, *2.0 ** np.arange(-40, 1)]))
    h, start = top - v * v, (top - 300) / 100
    w = -((FC / f) ** 2) * v * v / 100 * (2 * start - v * v / 100)  # 1 - X from the reflection down, without cancellation
    reference = 200 + np.sum(dv * 2 * v * group_index_from_w(O, w, FB / f, 1e-3 * np.abs(h - 215)))
    got = float(virtual_height_km(Turning(ParabolicLayer(peak_ne_m3=PEAK)), f, mode=O, **SITE))
    assert got == pytest.approx(reference, abs=1e-5)


# ---------------------------------------------------------------- cyclotron resonance


@dataclass(frozen=True)
class Dipole:
    """A layer in a field that falls as 1/r^3 from 1.4 MHz at the ground."""

    layer: LayeredMedium

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        b = B_T * (6371.0 / (6371.0 + np.asarray(alt_km))) ** 3
        return MediumState(m.ne_m3, m.grad_ne_m3_km, m.dne_dt_m3_s, None, b[..., None] * np.array([0.0, 0.5, -np.sqrt(0.75)]))


LAYER = ChapmanLayer(peak_ne_m3=PEAK)
C_KM_S = 299792.458


def dipole_index_squared(alt_km, freq_hz):
    """Square of the index of the X wave in ``Dipole(LAYER)``, at a height that may be complex."""
    z = (alt_km - LAYER.peak_km) / LAYER.scale_km
    x = (FC / freq_hz) ** 2 * np.exp(0.5 * (1 - z - np.exp(-z)))
    y = FB / freq_hz * (6371.0 / (6371.0 + alt_km)) ** 3
    a, c2 = 0.125 * y * y, 0.75 * y * y  # sin^2 = 1/4, cos^2 = 3/4
    return 1 - x * (1 - x) / (1 - x - a - np.sqrt(a * a + c2 * (1 - x) ** 2))


def dipole_group_index(alt_km, freq_hz, e=1e-7):
    n = np.sqrt(dipole_index_squared(alt_km, freq_hz))
    up, down = (dipole_index_squared(alt_km, freq_hz * (1 + s * e)) for s in (1, -1))
    return n + (up - down) / (4 * e * n)


def crossing_km(freq_hz):
    return 6371.0 * ((FB / freq_hz) ** (1 / 3) - 1)


def passed_share(freq_hz):
    """Budden's exp(-pi eta), eta = k X L (1 + cos^2)/2, with the length L of the field, (Re + h)/3."""
    alt = crossing_km(freq_hz)
    x = float(plasma_frequency_hz(LAYER.profile(np.array(alt))[0]) / freq_hz) ** 2
    return np.exp(-np.pi * 2 * np.pi * freq_hz / C_KM_S * x * (6371.0 + alt) / 3 * 1.75 / 2)


def dipole_height(freq_hz, r=5.0):
    """h' with a half circle around the resonance instead of the way through it: the real part is the finite part of the integral."""
    top, at = reflection_height_km(Dipole(LAYER), freq_hz, mode=X, **SITE), crossing_km(freq_hz)
    assert top > at + r
    z, w = panels(np.linspace(0, at - r, 20))
    below = np.sum(w * dipole_group_index(z, freq_hz))
    angle, w = panels(np.linspace(np.pi, 0, 9))
    away = r * np.exp(1j * angle)
    around = np.sum(w * 1j * away * dipole_group_index(at + away, freq_hz)).real
    t, w = panels(np.sqrt(top - at - r) * np.concatenate([[0.0], 2.0 ** np.arange(-4, 0.1, 0.25)]))
    return below + around + np.sum(w * 2 * t * dipole_group_index(top - t * t, freq_hz))


def test_resonance_that_stops_the_wave_is_no_echo():
    """At 1.285 and 1.32 MHz fB = f where X is 1.3 and 3e-5: nothing of the wave passes."""
    medium = Dipole(LAYER)
    gram = ionogram(medium, [1.285e6, 1.32e6], modes=[X], **SITE)
    assert passed_share(1.32e6) < 0.1
    assert list(gram.status[0]) == [RayStatus.FAILED] * 2
    assert np.isnan(gram.virtual_height_km).all()
    # reflected before it gets there
    assert ionogram(medium, [1.24e6], modes=[X], **SITE).status[0, 0] is RayStatus.REFLECTED


def test_resonance_in_free_space():
    gram = ionogram(Dipole(ParabolicLayer(peak_ne_m3=PEAK)), [1.34e6, 1.41e6], modes=[X], **SITE)
    assert list(gram.status[0]) == [RayStatus.REFLECTED] * 2


@pytest.mark.parametrize("limit", [None, 0.99])
def test_resonance_limit_is_the_share_that_passes(limit):
    """The status changes from FAILED to REFLECTED where Budden's share exceeds the limit."""
    edge = brentq(lambda f: passed_share(f) - (limit or 0.97), 1.32e6, 1.35e6)
    params = None if limit is None else default_parameters().with_overrides({"vertical.min_passed_share": limit})
    gram = ionogram(Dipole(LAYER), [edge - 100.0, edge + 100.0], modes=[X], params=params, **SITE)
    assert list(gram.status[0]) == [RayStatus.FAILED, RayStatus.REFLECTED]


@pytest.mark.parametrize("freq_hz", [1.329e6, 1.33e6, 1.335e6, 1.34e6, 1.38e6, 1.399e6])
def test_delay_through_a_weak_resonance(freq_hz):
    """The delay is the finite part of the integral, and the neighbourhood that is left out can have any width."""
    reference = dipole_height(freq_hz)
    assert dipole_height(freq_hz, 4.0) == pytest.approx(reference, abs=1e-6)
    for half_width in (0.025, 0.05, 0.1):
        params = default_parameters().with_overrides({"vertical.resonance_half_width_km": half_width})
        got = float(virtual_height_km(Dipole(LAYER), freq_hz, mode=X, params=params, **SITE))
        assert got == pytest.approx(reference, abs=0.02)


def test_weak_resonances_leave_a_smooth_trace():
    """From 1.33 MHz, through fB at the ground (1.4 MHz), to 1.45 MHz."""
    f = np.arange(1.330e6, 1.4501e6, 2.5e3)
    gram = ionogram(Dipole(LAYER), f, modes=[X], **SITE)
    assert list(gram.status[0]) == [RayStatus.REFLECTED] * f.size
    # falling, ever more slowly: no step where the resonance leaves the ground
    steps = np.diff(gram.virtual_height_km[0])
    assert (steps < 0).all()
    assert (np.diff(steps) > 0).all()


def test_resonance_at_the_ends_of_the_medium():
    """The neighbourhood is cut at the ground and at the top."""
    f = FB * (6371.0 / (6371.0 + np.array([0.0, 0.02]))) ** 3
    got = virtual_height_km(Dipole(LAYER), f, mode=X, **SITE)
    assert got == pytest.approx(float(virtual_height_km(Dipole(LAYER), FB * 1.00001, mode=X, **SITE)), abs=0.05)
    params = default_parameters().with_overrides({"vertical.scan_top_km": 600.0})
    empty = Dipole(ParabolicLayer(peak_ne_m3=1e6))
    top = FB * (6371.0 / (6371.0 + 599.97)) ** 3
    assert ionogram(empty, [top], modes=[X], params=params, **SITE).status[0, 0] is RayStatus.PENETRATED


def test_passed_share_must_be_below_one():
    params = default_parameters().with_overrides({"vertical.min_passed_share": 1.0})
    with pytest.raises(ConfigError, match="min_passed_share"):
        ionogram(Dipole(LAYER), [5e6], modes=[X], params=params, **SITE)


def test_reflection_next_to_a_resonance_is_no_echo():
    """fB = f right at the sharp lower edge of a layer: free space below, but the wave is stopped within metres."""
    alt = 200.0 + 1e-4
    f = FB * (6371.0 / (6371.0 + alt)) ** 3
    assert ionogram(Dipole(ParabolicLayer(peak_ne_m3=PEAK)), [f], modes=[X], **SITE).status[0, 0] is RayStatus.FAILED


# ---------------------------------------------------------------- peaks and thin layers


@dataclass(frozen=True)
class Sum(LayeredMedium):
    layers: tuple = ()
    declares: bool = True

    def profile(self, alt_km):
        parts = [m.profile(alt_km) for m in self.layers]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def thin_layers(self):
        return tuple(t for m in self.layers for t in m.thin_layers()) if self.declares else ()


@pytest.mark.parametrize("mode", [O, X])
def test_rounding_makes_no_layer(mode):
    """With a constant field fx is flat to the last digit below 80 km, and rounding used to give nine peaks there."""
    peaks = layer_peaks(ChapmanLayer(peak_ne_m3=PEAK, b_enu_t=field(30.0)), mode=mode, **SITE)
    np.testing.assert_allclose(peaks.alt_km, [300.0], atol=1e-4)
    two = Sum(
        layers=(ChapmanLayer(peak_ne_m3=0.1 * PEAK, peak_km=110.0, scale_km=6.0), ChapmanLayer(peak_ne_m3=PEAK)),
        b_enu_t=field(30.0),
    )
    assert layer_peaks(two, mode=mode, **SITE).alt_km.size == 2


F_LAYER = ParabolicLayer(peak_ne_m3=PEAK)


@pytest.mark.parametrize("thickness_km", [0.2, 0.1, 0.03])
def test_declared_thin_layer_is_always_seen(thickness_km):
    """Es of 6 MHz at 41 heights: it reflects 5 MHz, and delays 6.0006 MHz by the closed form of a passed parabola."""
    half, k = thickness_km / 2, 6 / 6.0006
    delay = 2 * half * (np.arcsinh(k / np.sqrt(1 - k * k)) / k - 1)
    f_echo = virtual_height_km(F_LAYER, 6.0006e6, **SITE)
    for peak_km in np.linspace(104.6, 105.6, 41):
        es = ParabolicLayer(peak_ne_m3=float(density_from_plasma_frequency_m3(6e6)), peak_km=peak_km, half_thickness_km=half)
        medium = Sum(layers=(es, F_LAYER))
        turn = peak_km - half * np.sqrt(1 - (5 / 6) ** 2)
        assert reflection_height_km(medium, 5e6, **SITE) == pytest.approx(turn, abs=1e-8)
        assert virtual_height_km(medium, 6.0006e6, **SITE) - f_echo == pytest.approx(delay, abs=1e-5)
    assert layer_peaks(medium, **SITE).critical_hz[0] == pytest.approx(6e6, rel=1e-12)


def test_undeclared_layer_depends_on_the_scan():
    """What the documentation says: without a declaration, only the scan step decides."""
    es = ParabolicLayer(peak_ne_m3=float(density_from_plasma_frequency_m3(6e6)), peak_km=105.05, half_thickness_km=0.015)
    silent = Sum(layers=(es, F_LAYER), declares=False)
    assert reflection_height_km(silent, 5e6, **SITE) > 200.0
    assert reflection_height_km(silent, 5e6, scan_step_km=0.01, **SITE) < 106.0


def test_thin_layer_above_the_medium_is_harmless():
    es = EpsteinLayer(peak_km=105.0, scale_km=0.1, top_km=104.9)
    assert np.isnan(reflection_height_km(es, 5e6, **SITE))


# ---------------------------------------------------------------- broken media, ends of the frequency range


@dataclass(frozen=True)
class Broken:
    """Chapman layer whose field is NaN above a height."""

    above_km: float

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = ChapmanLayer(peak_ne_m3=PEAK, b_enu_t=field(30.0)).state(lat_deg, lon_deg, alt_km, time_s)
        b = np.where((np.asarray(alt_km) > self.above_km)[..., None], np.nan, m.b_t)
        return replace(m, b_t=b)


@pytest.mark.parametrize("above_km", [-1.0, 150.0])
@pytest.mark.parametrize("mode", [O, X])
def test_nan_field_is_refused_at_once(above_km, mode):
    start = time.perf_counter()
    with pytest.raises(InputError, match="field is not finite"):
        virtual_height_km(Broken(above_km), 3e6, mode=mode, **SITE)
    assert time.perf_counter() - start < 2.0
    assert np.isfinite(virtual_height_km(Broken(above_km), 3e6, **SITE))  # without a field it does not matter


class Rough(LayeredMedium):
    """A layer with noise that no quadrature can follow."""

    def profile(self, alt_km):
        ne, slope = ParabolicLayer(peak_ne_m3=PEAK).profile(alt_km)
        return ne * (1 + 1e-2 * np.sin(1e9 * alt_km)), slope


def test_number_of_cells_is_bounded():
    with pytest.raises(ConvergenceError, match="cells"):
        virtual_height_km(Rough(), 5e6, params=default_parameters().with_overrides({"vertical.max_cells": 2000}), **SITE)


@pytest.mark.parametrize("mode", list(Mode))
def test_no_wave_leaves_a_ground_in_plasma(mode):
    medium = UniformMedium(ne_m3=float(density_from_plasma_frequency_m3(5e6)), b_enu_t=field(30.0))
    for call in (reflection_height_km, virtual_height_km):
        with pytest.raises(InputError, match="no wave leaves"):
            call(medium, 4e6, mode=mode, **SITE)
    assert float(plasma_frequency_hz(medium.ne_m3)) == pytest.approx(5e6)


def test_frequency_next_to_the_critical_one():
    """The delay grows without limit there, but the calculation ends."""
    fc = float(plasma_frequency_hz(PEAK))
    h = virtual_height_km(ParabolicLayer(peak_ne_m3=PEAK), fc * (1 - np.array([1e-12, 1e-14, 0.0])), **SITE)
    assert np.all(h[:2] > 1000.0)


# ---------------------------------------------------------------- what ignoring collisions costs


@pytest.mark.parametrize(("nu_hz", "shift_km"), [(1e5, -1.0e-4), (1e6, -1.0e-2)])
def test_shift_by_collisions_that_is_neglected(nu_hz, shift_km):
    """The real part of the integral of n' along a path to the complex height where n = 0, for the Chapman layer at 3 MHz, no field."""
    f, z = 3e6, nu_hz / (2 * np.pi * 3e6)
    u = 1 - 1j * z

    def ratio(h):  # X/U at a complex height
        q = (h - 300) / 50
        return (FC / f) ** 2 * np.exp(0.5 * (1 - q - np.exp(-q))) / u

    top = complex(reflection_height_km(ChapmanLayer(peak_ne_m3=PEAK), f, **SITE))
    for _ in range(50):
        q = (top - 300) / 50
        top -= (ratio(top) - 1) / (ratio(top) * (np.exp(-q) - 1) / 100)
    v, dv = panels(np.linspace(0, 1, 41))
    r = ratio(top * (1 - v * v))
    group = (1 - r + 0.5 * (2 * r + 1j * z * r / u)) / np.sqrt(1 - r)  # f d(X/U)/df = -2 X/U - (X/U)(iZ/U)
    with_collisions = np.sum(dv * 2 * v * top * group).real
    without = float(virtual_height_km(ChapmanLayer(peak_ne_m3=PEAK), f, **SITE))
    assert with_collisions - without == pytest.approx(shift_km, rel=0.15)


def test_field_near_the_vertical_and_frequency_near_critical():
    """Where the slope of the layer vanishes, the correction near the reflection must not do harm."""
    f = FC * np.array([0.999, 0.99999])
    for angle in (0.01, 0.1, 1.0, 90.0):
        h = virtual_height_km(ParabolicLayer(peak_ne_m3=PEAK, b_enu_t=field(angle)), f, mode=O, **SITE)
        np.testing.assert_allclose(h, [parabola_height(O, x, angle) for x in f], rtol=0, atol=1e-4)


def test_longitude_reaches_the_medium_within_180_degrees():
    seen = []

    class Listening(ParabolicLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            seen.append(lon_deg)
            return super().state(lat_deg, lon_deg, alt_km, time_s)

    for lon, expected in ((280.0, -80.0), (-190.0, 170.0), (180.0, 180.0), (12.5, 12.5)):
        seen.clear()
        virtual_height_km(Listening(), 5e6, lat_deg=0.0, lon_deg=lon)
        assert set(seen) == {expected}
