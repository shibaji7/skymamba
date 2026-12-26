# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Coverage, skip distance and maximum usable frequency against closed forms."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from skymamba.contracts import RayStatus
from skymamba.errors import ConfigError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, ParabolicLayer, UniformMedium
from skymamba.sounding import Layer, Limit, coverage, muf, muf_estimate, skip_distance
from skymamba.sounding._fan import Plane, Search, Shortest
from skymamba.sounding.usable import _closing, _Reach
from skymamba.units import plasma_frequency_hz

from ..physics.closed_forms import parabolic_virtual_height_km
from . import quasi_parabolic as qp
from .cases import FAST, TX, NorthwardGradient, QuasiParabolic, to, with_es

Q = QuasiParabolic()
FC = Q.shape[0]


@pytest.mark.parametrize(("freq_hz", "elevation_deg"), [(7e6, 70.0), (12e6, 20.0), (25e6, 5.0)])
def test_the_closed_form_is_the_integral_it_stands_for(freq_hz, elevation_deg):
    fc, peak, half = Q.shape
    a = qp.RE_KM * np.cos(np.radians(elevation_deg))
    rm, rb, rho = qp.RE_KM + peak, qp.RE_KM + peak - half, freq_hz / fc

    def radial(r):
        return r * r - (r * r - (rb * (r - rm) / half) ** 2) / rho**2 - a * a

    top = np.min(np.roots(np.polyfit([rb, rb + 50, rm], [radial(rb), radial(rb + 50), radial(rm)], 2)))

    def inside(f):  # r = top - s^2 takes away the root at the turning point
        return quad(lambda s: 2 * s * f(top - s * s) / np.sqrt(radial(top - s * s)), 0, np.sqrt(top - rb), epsabs=1e-9)[0]

    below = np.sqrt(rb**2 - a**2) - qp.RE_KM * np.sin(np.radians(elevation_deg))
    ground = 2 * qp.RE_KM * (np.arccos(a / rb) - np.radians(elevation_deg) + inside(lambda r: a / r))
    distance, group = qp.hop(freq_hz, elevation_deg, *Q.shape)
    assert distance == pytest.approx(ground, abs=1e-5)
    assert group == pytest.approx(2 * (below + inside(lambda r: r)), abs=1e-5)


def test_coverage_of_a_quasi_parabolic_layer():
    freq_hz = 12e6
    # the last ray is 0.003 deg below penetration, where the usual tolerance of the tracer (1e-8 km) grows to 0.01 km on the ground
    t = coverage(Q, freq_hz, 60.0, **TX, params=FAST.with_overrides({"ray2d.tol_km": 1e-10}))
    down = t["status"] == RayStatus.GROUND
    limit = qp.highest_elevation_deg(freq_hz, *Q.shape)
    np.testing.assert_array_equal(down, t["elevation_deg"] < limit)
    exact = np.array([qp.hop(freq_hz, e, *Q.shape) for e in t["elevation_deg"][down]]).T
    np.testing.assert_allclose(t["ground_distance_km"][down], exact[0], atol=1e-4)
    np.testing.assert_allclose(t["group_path_km"][down], exact[1], atol=1e-4)
    np.testing.assert_allclose(t["delay_ms"][down], exact[1] / 299.792458, atol=1e-5)
    assert set(t["layer"][down]) == {"F"} and set(t["layer"][~down]) == {""}
    assert np.isnan(t["ground_distance_km"][~down]).all() and np.isnan(t["apex_km"][~down]).all()


def test_coverage_of_free_space_and_of_chosen_elevations():
    t = coverage(UniformMedium(), 10e6, 0.0, elevation_deg=[30.0, 10.0], **TX)
    assert t["elevation_deg"].tolist() == [10.0, 30.0] and set(t["status"]) == {"penetrated"}


@pytest.mark.parametrize("freq_hz", [10e6, 14e6, 25e6])
def test_skip_distance(freq_hz):
    s = skip_distance(Q, freq_hz, 60.0, **TX, params=FAST)
    distance, elevation = qp.skip(freq_hz, *Q.shape)
    assert s.distance_km == pytest.approx(distance, abs=0.02)  # sounding.tol_km is 0.01
    assert s.elevation_deg == pytest.approx(elevation, abs=0.05)
    assert (s.limit, s.layer) == (Limit.MERGE, Layer.F)


def test_no_skip_zone_below_the_critical_frequency():
    s = skip_distance(Q, 0.9 * FC, 60.0, **TX, params=FAST)
    assert (s.distance_km, s.limit) == (0.0, Limit.VERTICAL)


@pytest.mark.parametrize("azimuth_deg", [0.0, 180.0])
def test_no_skip_zone_under_a_tilted_layer_to_either_side(azimuth_deg):
    """The ray straight up lands 3 km to the south. The way there and the way back have the same skip distance: none."""
    s = skip_distance(NorthwardGradient(ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0), 0.02), 7e6, azimuth_deg, **TX, params=FAST)
    assert (s.distance_km, s.limit) == (0.0, Limit.VERTICAL)


def test_nothing_lands():
    s = skip_distance(UniformMedium(), 10e6, 60.0, **TX, params=FAST)
    assert np.isnan(s.distance_km) and s.layer is s.limit is s.ray is None
    m = muf(UniformMedium(), **TX, **to(1000.0), params=FAST)
    assert np.isnan(m.freq_hz) and m.distance_km == pytest.approx(1000.0) and m.layer is m.ray is None
    assert np.isnan(muf_estimate(UniformMedium(), **TX, **to(1000.0)).freq_hz)


def test_the_lowest_ray_can_be_the_nearest():
    s = skip_distance(ChapmanLayer(peak_ne_m3=1e11, peak_km=110.0, scale_km=8.0), 15.35e6, 60.0, **TX, params=FAST)
    assert (s.limit, s.layer, s.elevation_deg) == (Limit.HORIZON, Layer.E, 1.0)


@pytest.mark.parametrize("distance_km", [1000.0, pytest.param(3000.0, marks=pytest.mark.slow)])
def test_muf_of_a_quasi_parabolic_layer(distance_km):
    m = muf(Q, **TX, **to(distance_km), params=FAST)
    assert m.freq_hz == pytest.approx(qp.muf_hz(distance_km, *Q.shape), rel=2e-5)  # muf.rel_tol is 1e-5
    assert (m.layer, m.limit) == (Layer.F, Limit.MERGE)
    assert m.group_path_km == pytest.approx(qp.hop(m.freq_hz, m.elevation_deg, *Q.shape)[1], abs=5.0)
    # the skip distance is the inverse
    back = skip_distance(Q, m.freq_hz, 60.0, **TX, params=FAST)
    assert back.distance_km == pytest.approx(distance_km, rel=1e-4)


THIN = ParabolicLayer(peak_ne_m3=1e11, peak_km=100.0, half_thickness_km=0.5)


def flat_muf_hz(distance_km):
    """Best secant law for `THIN` over a flat Earth, where it is exact: f = f_v sec(i) with tan(i) = D / 2h' (Martyn, Breit and Tuve)."""
    fc = float(plasma_frequency_hz(1e11))

    def minus(ratio):
        return -ratio * fc * np.hypot(1.0, 0.5 * distance_km / parabolic_virtual_height_km(ratio * fc, fc, 99.5, 0.5))

    best = -minimize_scalar(minus, bounds=(0.9, 1.0 - 1e-9), method="bounded", options={"xatol": 1e-10}).fun
    assert best == pytest.approx(fc * np.hypot(1.0, 0.5 * distance_km / 100.0), rel=1e-3)
    return best


def test_estimate_for_a_short_path_is_the_flat_secant_law():
    # over 40 km the Earth curves by D^2/8R = 0.03 km
    assert muf_estimate(THIN, **TX, **to(40.0)).freq_hz == pytest.approx(flat_muf_hz(40.0), rel=1e-4)


@pytest.mark.slow
def test_muf_of_a_short_path_under_a_thin_layer_follows_the_flat_secant_law():
    m = muf(THIN, **TX, **to(40.0), params=FAST)
    assert m.freq_hz == pytest.approx(flat_muf_hz(40.0), rel=1e-4)
    assert m.layer is Layer.ES


def test_muf_estimate_is_near_the_rays():
    e = muf_estimate(Q, **TX, **to(3000.0))
    assert e.freq_hz == pytest.approx(qp.muf_hz(3000.0, *Q.shape), rel=0.01) and e.layer is Layer.F
    assert muf_estimate(Q, **TX, **to(3000.0), curvature_factor=1.0).freq_hz == pytest.approx(e.freq_hz / e.curvature_factor)
    assert e.virtual_height_km == pytest.approx(parabolic_virtual_height_km(e.vertical_freq_hz, FC, 200.0, 100.0), rel=0.02)
    # an E layer is below the horizon of both ends
    assert np.isnan(muf_estimate(ChapmanLayer(peak_ne_m3=1e11, peak_km=110.0, scale_km=8.0), **TX, **to(4000.0)).freq_hz)


@pytest.mark.slow
def test_beyond_the_horizon_the_lowest_ray_sets_the_muf():
    # an E layer carries one hop to about 2000 km; farther away there is only the lowest ray, just before it goes through
    layer = QuasiParabolic(peak_ne_m3=1e11, peak_km=110.0, half_km=20.0)
    m = muf(layer, **TX, **to(3000.0), params=FAST)
    last = brentq(lambda f: qp.highest_elevation_deg(f, *layer.shape) - 1.0, 13e6, 15.6e6)
    exact = brentq(lambda f: qp.hop(f, 1.0, *layer.shape)[0] - 3000.0, 15.4e6, last * (1 - 1e-8))
    assert m.freq_hz == pytest.approx(exact, rel=2e-5) and exact < last
    assert (m.limit, m.layer, m.elevation_deg) == (Limit.HORIZON, Layer.E, 1.0)


def test_muf_of_a_layer_that_is_not_there():
    m = muf(Q, **TX, **to(1000.0), layer="E", params=FAST)
    assert np.isnan(m.freq_hz) and m.layer is None


@pytest.mark.slow
def test_muf_of_each_layer():
    medium = with_es(foEs_hz=5e6)
    best, f_layer = (muf(medium, **TX, **to(1000.0), layer=x, params=FAST) for x in (None, "F"))
    assert best.layer is Layer.ES and f_layer.layer is Layer.F and best.freq_hz > f_layer.freq_hz
    alone = muf(ChapmanLayer(), **TX, **to(1000.0), params=FAST)
    assert f_layer.freq_hz == pytest.approx(alone.freq_hz, rel=2e-3)  # its rays cross the Es layer at 15 MHz


class Path:
    """Miss in km for each frequency, which closes at 10.7 MHz: with a jump, or as a parabola. The guess is given."""

    def __init__(self, jumps, guess_hz):
        self.jumps, self.guess_hz, self.asked = jumps, guess_hz, []

    def __call__(self, freq_hz):
        x = freq_hz / 10.7e6 - 1.0
        return (1e5 if x > 0 else -300.0) if self.jumps else 5000.0 * x + 3000.0 * x * x

    def look(self, freqs_hz):
        self.asked += freqs_hz

    def guess(self, lo_hz, hi_hz):
        return self.guess_hz


@pytest.mark.parametrize("jumps", [True, False])
@pytest.mark.parametrize(("guess_hz", "most"), [(10.7e6 + 20.0, 2), (10.7e6 + 5e3, 40), (None, 40)])
def test_the_muf_does_not_depend_on_a_good_guess(jumps, guess_hz, most):
    path = Path(jumps, guess_hz)
    f = _closing(path, 1e7, 1.15e7, 100.0)
    assert abs(f - 10.7e6) <= 100.0 and len(path.asked) <= most
    assert path(f) <= 0 or not jumps  # at a jump, the side that is open


def test_there_is_no_guess_between_two_layers():
    reach = _Reach(Plane(Q, 40.0, -80.0, 60.0, 0.0, FAST), 1000.0, Search.read(FAST), None)
    reach.known = {f: Shortest(d, 20.0, layer, None, False) for f, d, layer in ((1e7, 900.0, Layer.F), (1.1e7, 1100.0, Layer.ES))}
    assert reach.guess(1e7, 1.1e7) is None
    # steep rays go through the whole layer at both frequencies in between and beyond
    reach.known = {f: Shortest(d, 88.0, Layer.F, None, False) for f, d in ((2e7, 900.0), (3e7, 1100.0))}
    assert reach.guess(2e7, 3e7) is None


def test_bad_arguments():
    with pytest.raises(InputError, match="freq_hz"):
        skip_distance(Q, 0.0, 60.0, **TX)
    with pytest.raises(InputError, match="azimuth_deg"):
        skip_distance(Q, 1e7, np.nan, **TX)
    with pytest.raises(InputError, match="position"):
        coverage(Q, 1e7, 60.0, tx_lat_deg=91.0, tx_lon_deg=0.0)
    with pytest.raises(InputError, match="same place"):
        muf(Q, **TX, rx_lat_deg=40.0, rx_lon_deg=-80.0)
    with pytest.raises(ValueError, match="Layer"):
        skip_distance(Q, 1e7, 60.0, layer="D", **TX)
    with pytest.raises(ConfigError, match=r"sounding\.tol_km"):
        skip_distance(Q, 1e7, 60.0, **TX, params=FAST.with_overrides({"sounding.tol_km": 0.0}))
    with pytest.raises(InputError, match="min_elevation_deg"):
        skip_distance(Q, 1e7, 60.0, **TX, params=FAST.with_overrides({"sounding.min_elevation_deg": 90.0}))
