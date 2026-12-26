# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""3D rays in a layered ionosphere, against integrals and closed forms that do not use the tracer."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pytest
from scipy import constants as si
from scipy.integrate import quad
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.contracts import RayStatus
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, LayeredMedium, ParabolicLayer
from skymamba.raytrace.ray3d import trace, trace_one
from skymamba.units import density_from_plasma_frequency_m3

from .closed_forms import parabolic_virtual_height_km

K_HZ2_M3 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)  # 80.6


def ground_range_km(ray):
    """Haversine formula."""
    p1, p2 = np.radians(ray.lat_deg[[0, -1]])
    dl = np.radians(ray.lon_deg[-1] - ray.lon_deg[0])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * RE_KM * np.arcsin(np.sqrt(h))


def bouguer(density, freq_hz, elevation_deg, top_km):
    """Range, group path, phase path and length of the ray from ground to ground below ``top_km`` in a spherically layered medium.

    Bouguer: n r cos(elevation) = b. With q(r) = sqrt(n^2 - b^2/r^2): d(range angle) = b dr / (r^2 q), group path dr/q, phase path
    n^2 dr/q, length n dr/q. The square-root singularity at the turning point is removed by r = r_t - u^2.
    """
    b = RE_KM * np.cos(np.radians(elevation_deg))

    def q2(r):
        return 1.0 - K_HZ2_M3 * density(r - RE_KM) / freq_hz**2 - (b / r) ** 2

    r = RE_KM + np.linspace(0.0, top_km, 20001)[1:]
    first = np.flatnonzero(np.array([q2(v) for v in r]) < 0)[0]
    rt = brentq(q2, r[first - 1], r[first], xtol=1e-12, rtol=1e-15)
    slope = (q2(rt) - q2(rt - 1e-4)) / 1e-4

    def integral(weight):
        def f(u):
            s = q2(rt - u * u)
            q_over_u = np.sqrt(s) / u if u > 1e-3 and s > 0 else np.sqrt(-slope)
            return 2.0 * weight(rt - u * u) / q_over_u

        edges = np.sqrt(
            rt - RE_KM - np.array([rt - RE_KM, *[h for h in (300.0, 200.0, 150.0, 100.0) if h < rt - RE_KM - 1], 0.0])
        )
        return 2.0 * sum(quad(f, a, c, epsabs=1e-8, epsrel=1e-10, limit=400)[0] for a, c in pairwise(edges))

    def n2(r):
        return 1.0 - K_HZ2_M3 * density(r - RE_KM) / freq_hz**2

    return (
        integral(lambda r: RE_KM * b / r**2),
        integral(lambda r: 1.0),
        integral(n2),
        integral(lambda r: np.sqrt(n2(r))),
    )


@pytest.mark.parametrize("ratio", [0.3, 0.7, 0.9, 0.97])
@pytest.mark.parametrize("elevation", [90.0, 89.9])
def test_vertical_group_delay_of_a_parabolic_layer(ratio, elevation):
    critical = 9e6
    layer = ParabolicLayer(peak_ne_m3=float(density_from_plasma_frequency_m3(critical)), peak_km=300, half_thickness_km=100)
    ray = trace_one(layer, ratio * critical, elevation, 33.0, tx_lat_deg=50, tx_lon_deg=5)
    assert ray.status is RayStatus.GROUND
    expected = parabolic_virtual_height_km(ratio * critical, critical, 200.0, 100.0)
    assert ray.group_path_km[-1] / 2 == pytest.approx(expected, abs=0.01)


def test_bouguer_invariant_and_great_circle_plane():
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    rays = trace(layer, 12e6, [5.0, 12.0, 25.0, 38.0], [[0.0], [73.0], [200.0]], tx_lat_deg=62, tx_lon_deg=-30)
    for ray in rays:
        n = np.sqrt(1 - K_HZ2_M3 * layer.profile(ray.alt_km)[0] / ray.freq_hz**2)
        invariant = n * (RE_KM + ray.alt_km) * np.hypot(ray.direction[:, 0], ray.direction[:, 1])
        assert np.abs(invariant / invariant[0] - 1).max() < 1e-7
        # out of the plane of launch
        la, lo = np.radians(ray.lat_deg), np.radians(ray.lon_deg)
        up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
        a, p0, l0 = np.radians(ray.meta["azimuth_deg"]), la[0], lo[0]
        east = np.array([-np.sin(l0), np.cos(l0), 0])
        north = np.array([-np.sin(p0) * np.cos(l0), -np.sin(p0) * np.sin(l0), np.cos(p0)])
        normal = np.cross(np.sin(a) * east + np.cos(a) * north, up[0])
        assert np.abs((RE_KM + ray.alt_km) * (up @ normal)).max() < 1e-6


def test_range_does_not_depend_on_azimuth_or_place():
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    ranges = [
        ground_range_km(r)
        for lat, lon in ((0, 0), (62, -30), (-89, 100))
        for r in trace(layer, 12e6, 20.0, np.arange(0, 360, 45.0), tx_lat_deg=lat, tx_lon_deg=lon)
    ]
    assert np.ptp(ranges) < 1e-4


@pytest.mark.parametrize("freq", [5e6, 10e6, 18e6])
def test_chapman_layer_against_the_bouguer_integrals(freq):
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    elevations = {5e6: [3, 20, 50, 80], 10e6: [3, 20, 35, 55], 18e6: [2, 8, 14, 17]}[freq]
    for ray in trace(layer, freq, elevations, 111.0, tx_lat_deg=40, tx_lon_deg=0):
        expected = bouguer(lambda h: layer.profile(np.asarray(h))[0], freq, ray.meta["elevation_deg"], 300.0)
        got = ground_range_km(ray), ray.group_path_km[-1], ray.phase_path_km[-1], ray.ray_length_km[-1]
        np.testing.assert_allclose(got, expected, atol=0.05)


@dataclass(frozen=True)
class QuasiParabolicLayer(LayeredMedium):
    """fp^2 = fc^2 [1 - ((r - rm)/ym)^2 (rb/r)^2] between rb = rm - ym and rm rb/(rb - ym), zero outside."""

    fc_hz: float = 8e6
    peak_km: float = 300.0
    half_thickness_km: float = 100.0

    def profile(self, alt_km):
        r, rm, ym = RE_KM + alt_km, RE_KM + self.peak_km, self.half_thickness_km
        rb = rm - ym
        nm = self.fc_hz**2 / K_HZ2_M3
        inside = (r > rb) & (r < rm * rb / (rb - ym))
        ne = nm * (1 - ((r - rm) / ym) ** 2 * (rb / r) ** 2)
        dne = -2 * nm * (rb / ym) ** 2 * (r - rm) * rm / r**3
        return np.where(inside, ne, 0.0), np.where(inside, dne, 0.0)


def quasi_parabolic(freq_hz, fc_hz, elevation_deg, peak_km, half_thickness_km):
    """Ground range and group path (Croft and Hoogasian 1968, Radio Science 3, 69-74), rays reflected below the peak."""
    rm, ym, r0, el = RE_KM + peak_km, half_thickness_km, RE_KM, np.radians(elevation_deg)
    rb, f = rm - ym, freq_hz / fc_hz
    a = 1 - 1 / f**2 + (rb / (f * ym)) ** 2
    b = -2 * rm * rb**2 / (f * ym) ** 2
    c = (rb * rm / (f * ym)) ** 2 - (r0 * np.cos(el)) ** 2
    g = np.arccos(r0 / rb * np.cos(el))  # elevation where the ray enters the layer
    disc = b**2 - 4 * a * c
    log_d = np.log(disc / (4 * c * (np.sin(g) + np.sqrt(c) / rb + b / (2 * np.sqrt(c))) ** 2))
    d = 2 * r0 * ((g - el) - r0 * np.cos(el) / (2 * np.sqrt(c)) * log_d)
    log_p = np.log(disc / (2 * a * rb + b + 2 * rb * np.sqrt(a) * np.sin(g)) ** 2)
    p = 2 * (rb * np.sin(g) - r0 * np.sin(el) + (-rb * np.sin(g) - b / (4 * np.sqrt(a)) * log_p) / a)
    return d, p


@pytest.mark.parametrize("freq", [6e6, 12e6, 20e6])
def test_quasi_parabolic_layer(freq):
    layer = QuasiParabolicLayer()
    elevations = {6e6: [5, 30, 60, 85], 12e6: [5, 20, 35, 37], 20e6: [2, 6, 12, 15]}[freq]
    for ray in trace(layer, freq, elevations, 280.0, tx_lat_deg=10, tx_lon_deg=0):
        d, p = quasi_parabolic(freq, layer.fc_hz, ray.meta["elevation_deg"], layer.peak_km, layer.half_thickness_km)
        # the published formula and the integral above check each other
        ref = bouguer(lambda h: layer.profile(np.asarray(h))[0], freq, ray.meta["elevation_deg"], 300.0)
        np.testing.assert_allclose((d, p), ref[:2], atol=1e-3)
        np.testing.assert_allclose((ground_range_km(ray), ray.group_path_km[-1]), (d, p), atol=0.01)


@pytest.mark.parametrize("scale", [0.5, 0.14])
def test_a_thin_layer_is_not_jumped(scale):
    """An Epstein layer 0.5 km thick (as scale, and as full width at a tenth of the peak): rays below its cut-off all come back."""
    layer = EpsteinLayer(peak_ne_m3=1e11, peak_km=105.0, scale_km=scale)
    # critical frequency 2.84 MHz; X at the peak 0.504 at 4 MHz, so rays that arrive with sin^2(elevation) < 0.504 are reflected
    elevations = np.random.default_rng(3).uniform(1.0, 43.0, 200)
    rays = trace(layer, 4e6, elevations, 0.0, tx_lat_deg=0, tx_lon_deg=0)
    assert {r.status for r in rays} == {RayStatus.GROUND}
    assert max(r.alt_km.max() for r in rays) < 105.0
    worst = 0.0
    for ray in rays[:12]:
        ref = bouguer(lambda h: layer.profile(np.asarray(h))[0], 4e6, ray.meta["elevation_deg"], 105.0)
        worst = max(worst, abs(ground_range_km(ray) - ref[0]), abs(ray.group_path_km[-1] - ref[1]))
    assert worst < 0.01


def test_a_thin_weak_layer_is_felt_by_every_ray():
    """A layer that lets all rays through still shortens the phase path by int X/2 dz / sin(elevation) to first order."""
    layer = EpsteinLayer(peak_ne_m3=1e9, peak_km=105.0, scale_km=0.14)
    x0 = K_HZ2_M3 * 1e9 / (4e6) ** 2
    rays = trace(layer, 4e6, np.linspace(40.0, 90.0, 100), 0.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=130.0)
    for r in rays:
        up = np.sqrt(1 - (RE_KM * np.cos(np.radians(r.meta["elevation_deg"])) / (RE_KM + 105)) ** 2)
        shortening = r.group_path_km[-1] - r.phase_path_km[-1]
        assert shortening == pytest.approx(2 * 0.14 * x0 / up, rel=0.01)  # group minus phase = int X dtau, int sech^2 = 2 a
