# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays in the great-circle plane against straight lines, Bouguer integrals, closed forms and an integration written here."""

import itertools
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, Mode, RayStatus, ThinLayer
from skymamba.errors import AccuracyWarning, ConfigError, GridError, InputError
from skymamba.ionosphere.analytic import (
    ChapmanLayer,
    EpsteinLayer,
    LayeredMedium,
    ParabolicLayer,
    PerturbedMedium,
    UniformMedium,
)
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.parameters import default_parameters
from skymamba.raytrace.ray2d import trace_plane
from skymamba.raytrace.ray3d import trace
from skymamba.raytrace.vertical import virtual_height_km
from skymamba.units import density_from_plasma_frequency_m3, plasma_frequency_hz

from .closed_forms import parabolic_virtual_height_km

TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
K = float(plasma_frequency_hz(1.0)) ** 2


def unit(lat_deg, lon_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def ground_range_km(ray, tx=TX):
    """Angle between the ends of the ray, by the chord (accurate at every distance)."""
    chord = np.linalg.norm(unit(ray.lat_deg[-1], ray.lon_deg[-1]) - unit(tx["tx_lat_deg"], tx["tx_lon_deg"]))
    return 2 * RE_KM * np.arcsin(chord / 2)


# ---------------------------------------------------------------- free space


@pytest.mark.parametrize("azimuth_deg", [0.0, 77.0, 180.0, 300.0])
def test_vacuum_is_a_straight_line(azimuth_deg):
    ray = trace_plane(UniformMedium(top_km=2000.0), 10e6, 3.0, azimuth_deg, max_path_km=3000.0, **TX)[0]
    assert ray.status is RayStatus.MAX_LENGTH
    el, az = np.radians([3.0, azimuth_deg])
    la, lo = np.radians([40.0, -80.0])
    east = np.array([-np.sin(lo), np.cos(lo), 0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    d = np.cos(el) * (np.sin(az) * east + np.cos(az) * north) + np.sin(el) * unit(40.0, -80.0)
    line = RE_KM * unit(40.0, -80.0) + ray.ray_length_km[:, None] * d
    where = (RE_KM + ray.alt_km)[:, None] * unit(ray.lat_deg, ray.lon_deg)
    assert np.linalg.norm(where - line, axis=1).max() < 1e-6  # asked: 1e-3 km
    assert ray.ray_length_km[-1] == pytest.approx(3000.0, abs=1e-9)
    np.testing.assert_allclose(ray.group_path_km, ray.ray_length_km, atol=1e-9)
    np.testing.assert_allclose(ray.phase_path_km, ray.ray_length_km, atol=1e-9)


@pytest.mark.parametrize("tx_lat_deg", [90.0, -90.0, 0.0])
def test_over_the_pole_and_the_date_line(tx_lat_deg):
    ray = trace_plane(UniformMedium(), 10e6, 10.0, 350.0, tx_lat_deg=tx_lat_deg, tx_lon_deg=179.5)[0]
    where = (RE_KM + ray.alt_km)[:, None] * unit(ray.lat_deg, ray.lon_deg)
    assert np.linalg.norm(where[-1] - where[0]) == pytest.approx(ray.ray_length_km[-1], abs=1e-8)
    assert np.abs(ray.lon_deg).max() <= 180.0
    np.testing.assert_allclose(np.linalg.norm(ray.direction, axis=1), 1.0, atol=1e-14)


# ---------------------------------------------------------------- layered media


def bouguer(medium, freq_hz, elevation_deg, cuts=()):
    """Ground range, group path, phase path and apex of a hop by quadrature: r n cos(elevation) is constant (Budden 1985, 10.34)."""

    def n2(r):
        return 1.0 - K / freq_hz**2 * float(medium.profile(np.asarray(r - RE_KM))[0])

    a = RE_KM * np.cos(np.radians(elevation_deg))

    def radial(r):
        return r * r * n2(r) - a * a

    r = RE_KM + np.arange(1.0, medium.peak_km, 0.05)
    i = int(np.argmax([radial(x) < 0 for x in r]))
    top = brentq(radial, r[i - 1], r[i], xtol=1e-13, rtol=1e-15)

    def integral(f):
        t = sorted(np.sqrt(top - RE_KM - h) for h in (0.0, *cuts) if h < top - RE_KM)

        def g(s):
            x = top - s * s
            return 2 * s * f(x) / np.sqrt(radial(x))

        return sum(quad(g, lo, hi, epsabs=1e-6, epsrel=1e-10)[0] for lo, hi in itertools.pairwise([0, *t]))

    return (
        2 * integral(lambda r: RE_KM * a / r),
        2 * integral(lambda r: r),
        2 * integral(lambda r: r * n2(r)),
        top - RE_KM,
    )


@pytest.mark.parametrize("elevation_deg", [3.0, 15.0, 30.0, 45.0, 60.0])
@pytest.mark.parametrize(("medium", "cuts"), [(ChapmanLayer(), (150, 200)), (ParabolicLayer(), (200,))])
def test_hop_against_bouguer_integrals(medium, cuts, elevation_deg):
    freq_hz = 10e6
    ray = trace_plane(medium, freq_hz, elevation_deg, 60.0, **TX)[0]
    ground, group, phase, apex = bouguer(medium, freq_hz, elevation_deg, cuts)
    assert ray.status is RayStatus.GROUND
    assert ground_range_km(ray) == pytest.approx(ground, abs=1e-3)  # asked: 0.05 km
    assert ray.group_path_km[-1] == pytest.approx(group, abs=1e-3)
    assert ray.phase_path_km[-1] == pytest.approx(phase, abs=1e-3)
    assert ray.alt_km.max() <= apex + 1e-6
    assert ray.alt_km.max() == pytest.approx(apex, abs=0.1)  # the nearest point of the path to the apex
    assert abs(ray.alt_km[-1]) < 1e-6  # asked: 1e-3 km


def quasi_parabolic(freq_hz, elevation_deg, critical_hz, peak_km, half_km):
    """Ground range and group path of a hop under a quasi-parabolic layer (Croft and Hoogasian 1968, Radio Science 3, 69, eqs. 7, 9)."""
    rm, rb, el = RE_KM + peak_km, RE_KM + peak_km - half_km, np.radians(elevation_deg)
    ratio = freq_hz / critical_hz
    a = 1 - 1 / ratio**2 + (rb / (ratio * half_km)) ** 2
    b = -2 * rm * rb**2 / (ratio * half_km) ** 2
    c = (rb * rm / (ratio * half_km)) ** 2 - (RE_KM * np.cos(el)) ** 2
    gamma = np.arccos(RE_KM / rb * np.cos(el))
    inside = np.log((b * b - 4 * a * c) / (4 * c * (np.sin(gamma) + np.sqrt(c) / rb + b / (2 * np.sqrt(c))) ** 2))
    ground = 2 * RE_KM * ((gamma - el) - RE_KM * np.cos(el) / (2 * np.sqrt(c)) * inside)
    log = np.log((b * b - 4 * a * c) / (2 * a * rb + b + 2 * rb * np.sqrt(a) * np.sin(gamma)) ** 2)
    group = 2 * (rb * np.sin(gamma) - RE_KM * np.sin(el) + (-rb * np.sin(gamma) - b / (4 * np.sqrt(a)) * log) / a)
    return ground, group


@dataclass(frozen=True)
class QuasiParabolic(LayeredMedium):
    """ne = peak (1 - ((r - rm)/ym)^2 (rb/r)^2) above the base rb."""

    peak_ne_m3: float = 1e12
    peak_km: float = 300.0
    half_km: float = 100.0

    def profile(self, alt_km):
        rm, rb, r = RE_KM + self.peak_km, RE_KM + self.peak_km - self.half_km, RE_KM + alt_km
        u = (r - rm) / self.half_km * rb / r
        inside = (r > rb) & (u < 1)
        slope = -2 * self.peak_ne_m3 * u * rb * rm / (self.half_km * r * r)
        return np.where(inside, self.peak_ne_m3 * (1 - u * u), 0.0), np.where(inside, slope, 0.0)


def test_quasi_parabolic_layer_exactly():
    el = np.array([2.0, 10.0, 25.0, 40.0, 55.0])
    rays = trace_plane(QuasiParabolic(), 10e6, el, 200.0, **TX)
    ground, group = quasi_parabolic(10e6, el, float(plasma_frequency_hz(1e12)), 300.0, 100.0)
    np.testing.assert_allclose([ground_range_km(r) for r in rays], ground, rtol=0, atol=1e-3)
    np.testing.assert_allclose([r.group_path_km[-1] for r in rays], group, rtol=0, atol=1e-3)


def test_bouguer_invariant():
    """r n cos(elevation) at every point, with n from the medium there."""
    medium = ChapmanLayer()
    for ray in trace_plane(medium, 10e6, [5.0, 20.0, 45.0, 62.0], 60.0, **TX):
        n = np.sqrt(1 - K / 10e6**2 * medium.profile(ray.alt_km)[0])
        level = np.hypot(ray.direction[:, 0], ray.direction[:, 1])
        invariant = (RE_KM + ray.alt_km) * n * level
        assert np.abs(invariant / invariant[0] - 1).max() < 1e-7
        assert ray.meta["dispersion_error"] < 1e-9


@pytest.mark.parametrize("medium", [ChapmanLayer(), ParabolicLayer()])
def test_vertical_ray_is_the_sounding(medium):
    f = 7e6
    up, near = trace_plane(medium, f, [90.0, 89.99], 60.0, **TX)
    h = float(virtual_height_km(medium, f, lat_deg=40.0, lon_deg=-80.0))
    assert up.group_path_km[-1] / 2 == pytest.approx(h, abs=1e-5)  # asked: 0.01 km
    assert near.group_path_km[-1] / 2 == pytest.approx(h, abs=1e-3)
    assert ground_range_km(up) < 1e-9
    assert up.ray_length_km[-1] / 2 == pytest.approx(up.alt_km.max(), abs=1e-5)


def test_martyn_theorem_in_the_flat_limit():
    """Flat Earth: the group path is 2 h'(f sin(el))/sin(el) (Martyn 1935, with Breit and Tuve 1926; Davies 1990, section 6.2).

    The curvature changes it in proportion to the height, so layers scaled to small heights approach it and the difference halves
    each time; its extrapolation to zero height must vanish.
    """
    el, f = 40.0, 10e6
    sine = np.sin(np.radians(el))
    miss = []
    for s in (0.08, 0.04, 0.02):
        medium = ParabolicLayer(peak_km=300 * s, half_thickness_km=100 * s)
        small = default_parameters().with_overrides({"ray2d.max_height_step_km": s, "ray2d.min_step_km": 1e-10})
        ray = trace_plane(medium, f, el, 60.0, params=small, tol=1e-11, **TX)[0]
        h = parabolic_virtual_height_km(f * sine, float(plasma_frequency_hz(1e12)), 200 * s, 100 * s)
        miss.append(ray.group_path_km[-1] * sine / (2 * h) - 1)
    assert miss[0] / miss[1] == pytest.approx(2.0, abs=0.02)
    extrapolated = (8 * miss[2] - 6 * miss[1] + miss[0]) / 3  # removes the terms in s and s^2
    assert abs(extrapolated) < 1e-7
    assert abs(miss[2]) < 2e-3


def test_thin_layer_is_not_jumped():
    """An Es layer of scale 0.15 km, passed by a 30 degree ray; the old tracer stepped over whole layers (T5)."""
    es = EpsteinLayer(peak_ne_m3=float(density_from_plasma_frequency_m3(4e6)), peak_km=105.033, scale_km=0.15)
    sine = np.sqrt(1 - (RE_KM / (RE_KM + 105.033) * np.cos(np.radians(30.0))) ** 2)
    low, high = (trace_plane(es, 4e6 / sine * x, 30.0, 60.0, **TX)[0] for x in (0.999, 1.001))
    assert low.status is RayStatus.GROUND
    assert low.alt_km.max() < 105.033
    assert high.status is RayStatus.PENETRATED


def turning_height_km(profile, freq_hz, elevation_deg, bottom_km, peak_km):
    """Height below the peak where n r = RE cos(elevation), by Bouguer's rule; None if the ray passes the peak."""
    b = RE_KM * np.cos(np.radians(elevation_deg))

    def q(h):
        return 1 - K * float(profile(np.asarray(h))) / freq_hz**2 - (b / (RE_KM + h)) ** 2

    return brentq(q, bottom_km, peak_km, xtol=1e-12) if q(peak_km) < 0 else None


FAN = np.arange(2.0, 91.0)


@pytest.mark.parametrize("thickness_km", [0.4, 0.3, 0.1, 0.03])
def test_a_thin_layer_with_sharp_edges_reflects_every_ray(thickness_km):
    """Its critical frequency is 11 MHz; at 10 MHz some of these rays used to step over it."""
    layer = ParabolicLayer(peak_ne_m3=1.5e12, peak_km=105.0, half_thickness_km=thickness_km / 2)
    for el, ray in zip(FAN, trace_plane(layer, 10e6, FAN, 60.0, **TX), strict=True):
        assert ray.status is RayStatus.GROUND, f"{el} deg"
        apex = turning_height_km(lambda h: layer.profile(h)[0], 10e6, el, 105.0 - thickness_km / 2, 105.0)
        assert ray.meta["apex_km"] == pytest.approx(apex, abs=1e-5)


@dataclass(frozen=True)
class Wall:
    """Free space with a dense wall at a distance along the equator, between 90 and 110 km."""

    at_km: float
    scale_km: float

    def thin_layers(self):
        return (ThinLayer(90.0, 110.0, np.inf, self.scale_km),)

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        _, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        u = (np.radians(lon) * RE_KM - self.at_km) / self.scale_km
        inside = np.abs(u) < 1
        grad = np.zeros((*alt.shape, 3))
        grad[..., 0] = np.where(inside, -2 * u / self.scale_km, 0.0) * 3e12 * RE_KM / (RE_KM + alt)
        return MediumState(np.where(inside, 3e12 * (1 - u * u), 0.0), grad, np.zeros(alt.shape))


@pytest.mark.parametrize("scale_km", [0.5, 0.015])
def test_a_wall_is_not_jumped_from_the_side(scale_km):
    for at_km in (2.0, 2.0 + 0.1 * scale_km, 2.7):  # at several phases of the steps
        wall = Wall(at_km, scale_km)
        rays = trace_plane(wall, 1e7, [0.1, 1.0, 3.0], 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0, tx_alt_km=100.0, max_path_km=5.0)
        for ray in rays:
            assert np.radians(ray.lon_deg.max()) * RE_KM < at_km
            assert ray.direction[-1, 0] < 0


def test_step_and_tolerance_do_not_decide_the_answer():
    el = [5.0, 20.0, 50.0]
    a = trace_plane(ChapmanLayer(), 10e6, el, 60.0, **TX)
    b = trace_plane(ChapmanLayer(), 10e6, el, 60.0, step_km=0.7, tol=1e-10, **TX)
    np.testing.assert_allclose([ground_range_km(r) for r in a], [ground_range_km(r) for r in b], rtol=0, atol=1e-4)


# ---------------------------------------------------------------- horizontal gradients


@dataclass(frozen=True)
class Tilted:
    """Chapman layer times ``1 + slope s + across q``, with s and q the sines of the angles along and to the right of a great circle."""

    slope: float = 0.0
    across: float = 0.0
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    azimuth_deg: float = 0.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        az, la, lo = np.radians([self.azimuth_deg, self.lat_deg, self.lon_deg])
        east = np.array([-np.sin(lo), np.cos(lo), 0])
        north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        ahead, right = np.sin(az) * east + np.cos(az) * north, np.cos(az) * east - np.sin(az) * north
        w = self.slope * ahead + self.across * right
        base = ChapmanLayer().state(lat, lon, alt, time_s)
        factor = 1 + unit(lat, lon) @ w
        a, o = np.radians(lat), np.radians(lon)
        e = np.stack([-np.sin(o), np.cos(o), 0 * o], axis=-1)
        n = np.stack([-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)], axis=-1)
        scale = base.ne_m3 / (RE_KM + alt)
        grad = np.stack([scale * (e @ w), scale * (n @ w), factor * base.grad_ne_m3_km[..., 2]], axis=-1)
        return MediumState(ne_m3=factor * base.ne_m3, grad_ne_m3_km=grad, dne_dt_m3_s=np.zeros(alt.shape))


def slope4(f, d):
    """Fourth-order central difference at zero."""
    return (8 * (f(d) - f(-d)) - f(2 * d) + f(-2 * d)) / (12 * d)


def independent_hop(slope, freq_hz, elevation_deg):
    """The same ray in Cartesian axes in the plane, with geometric length as the variable: d(n t)/ds = grad n, for y the first vertical."""
    layer = ChapmanLayer()

    def index(x, y):
        r = np.hypot(x, y)
        return np.sqrt(1 - K / freq_hz**2 * layer.profile(np.asarray(r - RE_KM))[0] * (1 + slope * x / r))

    def rates(s, w):
        x, y, px, py = w[:4]
        n, d = index(x, y), 1e-3
        gx, gy = (slope4(lambda t, i=i: index(x + t * i, y + t * (1 - i)), d) for i in (1, 0))
        return [px / n, py / n, gx, gy, 1 / n]

    def landed(s, w):
        return np.hypot(w[0], w[1]) - RE_KM + (1.0 if s < 1.0 else 0.0)

    landed.terminal, landed.direction = True, -1
    el = np.radians(elevation_deg)
    out = solve_ivp(
        rates, (0, 9000), [0, RE_KM, np.cos(el), np.sin(el), 0], "DOP853", rtol=1e-11, atol=1e-9, max_step=20.0, events=landed
    )
    x, y, *_, group = out.y_events[0][0]
    return RE_KM * np.arctan2(x, y), group


@pytest.mark.parametrize("place", [(0.0, 0.0, 0.0), (40.0, -80.0, 60.0), (-70.0, 170.0, 215.0)])
@pytest.mark.parametrize("elevation_deg", [15.0, 45.0])
def test_horizontal_gradient_against_another_integration(place, elevation_deg):
    """The density changes by 0.6 per radian along the path; the answer cannot depend on where the great circle lies."""
    lat, lon, az = place
    medium = Tilted(slope=0.6, lat_deg=lat, lon_deg=lon, azimuth_deg=az)
    tx = {"tx_lat_deg": lat, "tx_lon_deg": lon}
    ray = trace_plane(medium, 10e6, elevation_deg, az, **tx)[0]
    ground, group = independent_hop(0.6, 10e6, elevation_deg)
    assert ground_range_km(ray, tx) == pytest.approx(ground, abs=1e-3)  # asked: 0.01 km
    assert ray.group_path_km[-1] == pytest.approx(group, abs=1e-3)
    assert ray.meta["cross_gradient_per_km"] < 1e-12
    level = trace_plane(ChapmanLayer(), 10e6, elevation_deg, az, **tx)[0]
    assert abs(ground_range_km(level, tx) - ground) > 5.0  # the gradient matters


def assert_same_rays(flat, full, tol_km=1e-5):
    """Landing point, paths and apex of the plane rays and of those in three dimensions."""
    for a, b in zip(flat, full, strict=True):
        assert a.status is b.status
        ends = [(RE_KM + r.alt_km[-1]) * unit(r.lat_deg[-1], r.lon_deg[-1]) for r in (a, b)]
        miss = [np.linalg.norm(ends[0] - ends[1]), a.meta["apex_km"] - b.meta["apex_km"]]
        miss += [getattr(a, k)[-1] - getattr(b, k)[-1] for k in ("group_path_km", "phase_path_km", "ray_length_km")]
        assert np.abs(miss).max() < tol_km, f"{a.meta['elevation_deg']} deg: {miss}"


# rays that pass the layer are compared at 900 km: the top of the medium is only found within edge_tol_km
BELOW_THE_TOP = {"stop_alt_km": 900.0}


@pytest.mark.parametrize("freq_hz", [5e6, 10e6, 20e6])
@pytest.mark.parametrize(("medium", "tol"), [(ChapmanLayer(), None), (QuasiParabolic(), 1e-10)])
def test_level_layers_as_in_three_dimensions(medium, tol, freq_hz):
    """The kink at the base of the quasi-parabolic layer costs both tracers up to 4e-4 km with the default tolerance."""
    el, options = np.arange(3.0, 91.0, 6.0), {"tol": tol, **BELOW_THE_TOP, **TX}
    assert_same_rays(trace_plane(medium, freq_hz, el, 60.0, **options), trace(medium, freq_hz, el, 60.0, **options))


@pytest.mark.parametrize("place", [(0.0, 0.0, 90.0), (40.0, -80.0, 60.0), (-70.0, 170.0, 215.0)])
@pytest.mark.parametrize("freq_hz", [5e6, 10e6, 20e6])
def test_gradients_in_the_plane_as_in_three_dimensions(place, freq_hz):
    lat, lon, az = place
    medium, el = Tilted(slope=0.6, lat_deg=lat, lon_deg=lon, azimuth_deg=az), np.arange(3.0, 90.0, 6.0)
    options = {"tx_lat_deg": lat, "tx_lon_deg": lon, **BELOW_THE_TOP}
    assert_same_rays(trace_plane(medium, freq_hz, el, az, **options), trace(medium, freq_hz, el, az, **options))


@pytest.mark.parametrize("thickness_km", [1.0, 0.1])
def test_sporadic_e_as_in_three_dimensions(thickness_km):
    """foEs 4.5 MHz under an F region: at 10 MHz low rays come back from the layer and steep ones pass it."""
    f_region = ChapmanLayer()
    es = SporadicELayer(lat_deg=40.0, lon_deg=-80.0, foEs_hz=4.5e6, height_km=105.0, thickness_km=thickness_km)
    medium, el = PerturbedMedium(f_region, [es]), np.arange(2.0, 60.0, 2.0)
    flat = trace_plane(medium, 10e6, el, 60.0, **BELOW_THE_TOP, **TX)
    assert_same_rays(flat, trace(medium, 10e6, el, 60.0, **BELOW_THE_TOP, **TX))

    def profile(h):
        return medium.state(40.0, -80.0, h).ne_m3

    turned = [turning_height_km(profile, 10e6, e, 60.0, 105.0) for e in el]
    assert 0 < sum(h is not None for h in turned) < el.size
    for ray, h in zip(flat, turned, strict=True):
        if h is None:
            assert ray.meta["apex_km"] > 110.0
        else:
            assert ray.meta["apex_km"] == pytest.approx(h, abs=1e-5)


def sideways_in_three_dimensions(across, freq_hz, elevation_deg):
    """Distance of the landing point from the plane, to its right: the ray in Cartesian axes (along, right, up at the start)."""
    layer, density = ChapmanLayer(), K / freq_hz**2

    def rates(s, w):
        r = np.linalg.norm(w[:3])
        ne, slope = (float(v) for v in layer.profile(np.asarray(r - RE_KM)))
        up, factor = w[:3] / r, 1 + across * w[1] / r  # the density is that of Tilted(across=...)
        gradient = factor * slope * up + ne * across / r * (np.array([0.0, 1.0, 0.0]) - up[1] * up)
        return [*w[3:], *(-0.5 * density * gradient)]

    def landed(s, w):
        return np.linalg.norm(w[:3]) - RE_KM + (1.0 if s < 1.0 else 0.0)

    landed.terminal, landed.direction = True, -1
    el = np.radians(elevation_deg)
    start = [0, 0, RE_KM, np.cos(el), 0, np.sin(el)]
    out = solve_ivp(rates, (0, 9000), start, "DOP853", rtol=1e-11, atol=1e-10, max_step=20.0, events=landed)
    end = out.y_events[0][0][:3]
    return RE_KM * np.arcsin(end[1] / np.linalg.norm(end))


@pytest.mark.parametrize(("freq_hz", "elevation_deg"), [(10e6, 45.0), (10e6, 10.0), (20e6, 10.0), (5e6, 45.0)])
def test_estimated_sideways_push(freq_hz, elevation_deg):
    """The push depends on frequency and elevation, not on the gradient alone; the estimate is good to first order in the gradient."""
    estimates = []
    for across in (0.3, 3.0):
        medium = Tilted(across=across, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0)
        far = default_parameters().with_overrides({"ray2d.max_sideways_km": 1e3})
        ray = trace_plane(medium, freq_hz, elevation_deg, 60.0, params=far, **TX)[0]
        true = sideways_in_three_dimensions(across, freq_hz, elevation_deg)
        assert true < 0  # denser to the right, pushed to the left
        assert ray.meta["sideways_km"] == pytest.approx(true, rel=1e-3 * across)
        estimates.append(ray.meta["sideways_km"])
    assert estimates[1] == pytest.approx(10 * estimates[0], rel=1e-6)


def test_neglected_gradient_is_reported():
    """At 20 MHz and 10 degrees a gradient of X below 1e-4 per km pushes the ray 9 km, which must not pass without a warning."""
    medium = Tilted(across=0.2, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0)
    ray = trace_plane(medium, 10e6, 30.0, 60.0, **TX)[0]
    x = K / 10e6**2 * ChapmanLayer().profile(ray.alt_km)[0] / (RE_KM + ray.alt_km)
    assert ray.meta["cross_gradient_per_km"] == pytest.approx(0.2 * x.max(), rel=1e-9)
    steep = Tilted(across=3.0, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0)
    with pytest.warns(AccuracyWarning, match="sideways"):
        ray = trace_plane(steep, 20e6, 10.0, 60.0, **TX)[0]
    assert ray.meta["cross_gradient_per_km"] < 1e-4
    accepted = default_parameters().with_overrides({"ray2d.max_sideways_km": 50.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trace_plane(steep, 20e6, 10.0, 60.0, params=accepted, **TX)


# ---------------------------------------------------------------- how rays end


@dataclass(frozen=True)
class Strip:
    """A Chapman layer that exists only within 5 degrees of a latitude."""

    centre_deg: float = 40.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = ChapmanLayer().state(lat_deg, lon_deg, alt_km, time_s)
        outside = np.abs(np.broadcast_to(lat_deg, m.ne_m3.shape) - self.centre_deg) > 5.0
        ne, grad = np.where(outside, np.nan, m.ne_m3), np.where(outside[..., None], np.nan, m.grad_ne_m3_km)
        return MediumState(ne_m3=ne, grad_ne_m3_km=grad, dne_dt_m3_s=m.dne_dt_m3_s)


def test_every_status():
    medium = ParabolicLayer()
    ground, out = trace_plane(medium, 10e6, [20.0, 85.0], 60.0, **TX)
    assert (ground.status, out.status) == (RayStatus.GROUND, RayStatus.PENETRATED)
    assert 0 <= 1000.0 - out.alt_km[-1] < 2e-3
    side = trace_plane(Strip(), 10e6, 10.0, 0.0, **TX)[0]
    assert side.status is RayStatus.LEFT_GRID
    assert side.lat_deg[-1] == pytest.approx(45.0, abs=2e-5)
    short = trace_plane(medium, 10e6, 20.0, 60.0, max_path_km=123.0, **TX)[0]
    assert short.status is RayStatus.MAX_LENGTH
    assert short.group_path_km[-1] == pytest.approx(123.0, abs=1e-9)
    few = default_parameters().with_overrides({"ray2d.max_steps": 10})
    stuck = trace_plane(medium, 10e6, 20.0, 60.0, params=few, **TX)[0]
    assert stuck.status is RayStatus.FAILED
    assert "10 steps" in stuck.meta["reason"]


def test_target_height():
    """Upwards, downwards from a high transmitter, and only touched at the apex between two steps."""
    medium = ParabolicLayer()
    up = trace_plane(medium, 10e6, 20.0, 60.0, stop_alt_km=150.0, **TX)[0]
    assert up.status is RayStatus.TARGET_HEIGHT
    assert up.alt_km[-1] == pytest.approx(150.0, abs=1e-7)
    down = trace_plane(medium, 10e6, 20.0, 60.0, tx_alt_km=150.0, stop_alt_km=100.0, **TX)[0]
    assert down.status is RayStatus.TARGET_HEIGHT
    assert down.direction[-1, 2] < 0
    apex = bouguer(medium, 10e6, 20.0, (200,))[3]
    for miss, status in ((-1e-5, RayStatus.TARGET_HEIGHT), (1e-5, RayStatus.GROUND)):
        ray = trace_plane(medium, 10e6, 20.0, 60.0, stop_alt_km=apex + miss, **TX)[0]
        assert ray.status is status


@pytest.mark.parametrize("shift_km", [0.0, 5e-9, -5e-9])
def test_a_step_that_ends_on_the_stop_height_does_not_hide_it(shift_km):
    """Steps of 1 km straight up end within rounding of whole kilometres: just below, on, or just above the target."""
    for target in (1.0, 57.0, 120.0):
        for ray in trace_plane(
            UniformMedium(), 5e6, [89.0, 89.9, 90.0], 0.0, stop_alt_km=target + shift_km, max_path_km=300.0, **TX
        ):
            assert ray.status is RayStatus.TARGET_HEIGHT
            assert ray.alt_km[-1] == pytest.approx(target, abs=1e-7)


@pytest.mark.parametrize("elevation_deg", [10.0, 45.0, 89.0, 90.0])
def test_apex_is_the_turning_height(elevation_deg):
    apex = turning_height_km(lambda h: ChapmanLayer().profile(h)[0], 6e6, elevation_deg, 100.0, 300.0)
    assert trace_plane(ChapmanLayer(), 6e6, elevation_deg, 0.0, **TX)[0].meta["apex_km"] == pytest.approx(apex, abs=1e-5)
    stopped = trace_plane(ChapmanLayer(), 6e6, elevation_deg, 0.0, stop_alt_km=120.0, **TX)[0]
    assert stopped.meta["apex_km"] == pytest.approx(120.0)


def test_rays_do_not_influence_each_other():
    el = [5.0, 30.0, 80.0]
    together = trace_plane(ChapmanLayer(), 10e6, el, 60.0, **TX)
    for e, ray in zip(el, together, strict=True):
        alone = trace_plane(ChapmanLayer(), 10e6, e, 60.0, **TX)[0]
        assert ray.meta["elevation_deg"] == e
        assert ray.status is alone.status
        assert ray.group_path_km[-1] == pytest.approx(alone.group_path_km[-1], abs=1e-6)
        assert ray.lat_deg[-1] == pytest.approx(alone.lat_deg[-1], abs=1e-8)


def assert_identical(a, b):
    assert (a.freq_hz, a.status) == (b.freq_hz, b.status)
    for name in ("lat_deg", "lon_deg", "alt_km", "direction", "ray_length_km", "group_path_km", "phase_path_km"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert a.meta == b.meta


PATCH = {"length_km": 300.0, "width_km": 300.0, "azimuth_deg": 60.0, "tilt_deg": 1.0, "tilt_azimuth_deg": 60.0}
SEVERAL = [
    PerturbedMedium(ChapmanLayer(), [SporadicELayer(lat_deg=la, lon_deg=lo, foEs_hz=4.5e6, thickness_km=0.5, **options)])
    for la, lo, options in ((40.0, -80.0, {}), (41.0, -77.5, PATCH))
]


@pytest.mark.parametrize("medium", SEVERAL)
def test_a_batch_of_frequencies_is_the_separate_calls_to_the_last_bit(medium):
    """The ways to end are all there: ground, target height, the top, and too long a path.

    To the last bit, because the density of these media at a point does not depend on the other points asked for.
    """
    f, el = np.array([5e6, 9e6, 14e6, 30e6]), np.array([3.0, 20.0, 47.0, 80.0, 90.0])
    options = {"stop_alt_km": 180.0, "max_path_km": 1500.0, **TX}
    for kw in (TX, options):
        together = trace_plane(medium, f[:, None], el, 60.0, **kw)
        assert len(together) == f.size * el.size
        for i, one in enumerate(f):
            for a, b in zip(together[i * el.size : (i + 1) * el.size], trace_plane(medium, one, el, 60.0, **kw), strict=True):
                assert_identical(a, b)
    alone = trace_plane(medium, 14e6, 20.0, 60.0, **options)[0]
    assert_identical(together[2 * el.size + 1], alone)


def test_frequencies_and_elevations_broadcast():
    pairs = trace_plane(ChapmanLayer(), [6e6, 8e6], [20.0, 40.0], 60.0, **TX)
    assert [(r.freq_hz, r.meta["elevation_deg"]) for r in pairs] == [(6e6, 20.0), (8e6, 40.0)]
    assert [r.freq_hz for r in trace_plane(ChapmanLayer(), [6e6, 8e6], 20.0, 60.0, **TX)] == [6e6, 8e6]
    with pytest.raises(InputError, match="broadcast"):
        trace_plane(ChapmanLayer(), [6e6, 8e6, 9e6], [20.0, 40.0], 60.0, **TX)
    with pytest.raises(InputError, match="above 5e\\+06 Hz"):
        trace_plane(ParabolicLayer(), [2e7, 5e6], 20.0, 60.0, tx_alt_km=300.0, **TX)


# ---------------------------------------------------------------- settings and errors


def test_meta_and_settings():
    p = default_parameters().with_overrides({"ray2d.max_step_km": 2.0, "ray2d.tol_km": 1e-7})
    ray = trace_plane(ChapmanLayer(), 10e6, 20.0, 60.0, params=p, step_km=1.0, **TX)[0]
    assert ray.mode is Mode.ISOTROPIC
    assert (ray.meta["settings"]["max_step_km"], ray.meta["settings"]["tol_km"]) == (1.0, 1e-7)
    assert ray.meta["parameters"] == p.fingerprint()
    assert np.diff(ray.group_path_km).max() <= 1.0 + 1e-12
    assert trace_plane(ChapmanLayer(), 10e6, [], 60.0, **TX) == []


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"elevation_deg": 0.0}, InputError),
        ({"elevation_deg": 91.0}, InputError),
        ({"azimuth_deg": np.nan}, InputError),
        ({"azimuth_deg": [0.0, 1.0]}, InputError),
        ({"freq_hz": -1.0}, InputError),
        ({"freq_hz": [1e7, np.nan]}, InputError),
        ({"medium": 3}, InputError),
        ({"tx_lat_deg": 95.0}, InputError),
        ({"tx_lon_deg": np.inf}, InputError),
        ({"tx_alt_km": -1.0}, InputError),
        ({"tx_alt_km": 300.0, "freq_hz": 5e6}, InputError),
        ({"tx_alt_km": 1500.0}, GridError),
        ({"stop_alt_km": 0.0}, InputError),
        ({"step_km": 0.0}, ConfigError),
    ],
)
def test_bad_input(change, error):
    arguments = {"medium": ParabolicLayer(), "freq_hz": 10e6, "elevation_deg": 20.0, "azimuth_deg": 60.0, **TX} | change
    with pytest.raises(error):
        trace_plane(**arguments)


class Jump:
    """Uniform plasma above 100 km, with no gradient to feel."""

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        alt = np.asarray(alt_km)
        return MediumState(np.where(alt > 100, 1e10, 0.0), np.zeros((*alt.shape, 3)), np.zeros(alt.shape))


def test_a_jump_in_density_is_reported():
    with pytest.warns(AccuracyWarning, match="gradient"):
        ray = trace_plane(Jump(), 5e6, 50.0, 0.0, max_path_km=500.0, **TX)[0]
    assert ray.status is RayStatus.MAX_LENGTH
    assert ray.meta["dispersion_error"] > 1e-2
    calm = default_parameters().with_overrides({"ray2d.max_dispersion_error": 0.5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trace_plane(Jump(), 5e6, 50.0, 0.0, max_path_km=500.0, params=calm, **TX)


@dataclass(frozen=True)
class Broken(ChapmanLayer):
    """A medium with a mistake above 200 km."""

    what: str = ""

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = super().state(lat_deg, lon_deg, alt_km, time_s)
        high = np.asarray(alt_km) > 200.0
        if self.what == "density":
            return replace(m, ne_m3=np.where(high, -m.ne_m3, m.ne_m3))
        return replace(m, grad_ne_m3_km=np.where(high[..., None], np.nan, m.grad_ne_m3_km))


@pytest.mark.parametrize(("what", "message"), [("density", "negative"), ("gradient", "without its gradient")])
def test_a_broken_medium_is_an_error_and_not_a_ray(what, message):
    with pytest.raises(InputError, match=message):
        trace_plane(Broken(what=what), 5e6, 60.0, 0.0, **TX)


def test_a_medium_may_answer_anything_where_a_ray_has_no_position():
    """Out of the top a stage of the step has no position (NaN). A density without a gradient there is not an error of the medium."""
    asked = []

    class ZeroAtNoPlace(ParabolicLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            s = super().state(lat_deg, lon_deg, alt_km, time_s)
            nowhere = np.isnan(np.broadcast_to(alt_km, s.ne_m3.shape))
            asked.append(nowhere.any())
            slope = np.where(nowhere[..., None], np.nan, s.grad_ne_m3_km)
            return replace(s, ne_m3=np.where(nowhere, 0.0, s.ne_m3), grad_ne_m3_km=slope)

    rays = trace_plane(ZeroAtNoPlace(), 2e7, np.linspace(50.0, 90.0, 21), 0.0, **TX)
    assert any(asked)
    assert {r.status for r in rays} == {RayStatus.PENETRATED}


def test_every_ray2d_parameter_is_used():
    names = {p.name for p in default_parameters().params() if p.section == "ray2d"}
    assert set(trace_plane(ChapmanLayer(), 10e6, 20.0, 60.0, **TX)[0].meta["settings"]) == names
