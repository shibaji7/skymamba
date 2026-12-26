# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Amplitude along rays against the inverse square law, closed forms for layers, and the Airy function at the skip distance."""

from dataclasses import dataclass

import mpmath as mp
import numpy as np
import pytest
from scipy import constants as si
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.errors import AccuracyWarning, ConfigError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, LayeredMedium, UniformMedium
from skymamba.parameters import load_parameters
from skymamba.raytrace.focusing import free_space_field_v_m, trace_focused
from skymamba.raytrace.ray3d import trace
from skymamba.units import density_from_plasma_frequency_m3

from .test_ray3d_layers import bouguer

TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
VACUUM = UniformMedium(ne_m3=0.0)


@dataclass(frozen=True)
class QuasiParabolicLayer(LayeredMedium):
    """X = (fc/f)^2 (1 - ((r - rm)/ym)^2 (rb/r)^2) from rb = rm - ym up."""

    critical_hz: float = 9e6
    base_km: float = 200.0
    thickness_km: float = 100.0

    def profile(self, alt_km):
        r, rb = RE_KM + alt_km, RE_KM + self.base_km
        rm, ym = rb + self.thickness_km, self.thickness_km
        peak = float(density_from_plasma_frequency_m3(self.critical_hz))
        u = (r - rm) * rb / (ym * r)
        inside = (r > rb) & (np.abs(u) < 1)
        return np.where(inside, peak * (1 - u**2), 0.0), np.where(inside, -2 * peak * u * rb * rm / (ym * r**2), 0.0)


def quasi_parabolic_range(elevation_rad, freq_hz, layer):
    """Ground range (Croft and Hoogasian 1968, Radio Science 3, 69; from memory, and checked against quadrature below)."""
    f = mp.mpf(freq_hz) / layer.critical_hz
    rb = mp.mpf(RE_KM) + layer.base_km
    rm, ym = rb + layer.thickness_km, mp.mpf(layer.thickness_km)
    b = RE_KM * mp.cos(elevation_rad)
    gamma = mp.acos(b / rb)
    qa = 1 - 1 / f**2 + (rb / (f * ym)) ** 2
    qb = -2 * rm * rb**2 / (f * ym) ** 2
    qc = (rb * rm / (f * ym)) ** 2 - b**2
    inner = mp.sin(gamma) + mp.sqrt(qc) / rb + qb / (2 * mp.sqrt(qc))
    return 2 * RE_KM * (gamma - elevation_rad - b / (2 * mp.sqrt(qc)) * mp.log((qb**2 - 4 * qa * qc) / (4 * qc * inner**2)))


def layered_area(elevation_deg, slope, range_km):
    """Area of the wave front per solid angle at the ground: a ring of the sphere, seen along the ray, over cos(el) d(el) d(az)."""
    el = np.radians(elevation_deg)
    return RE_KM * np.sin(range_km / RE_KM) * abs(slope) * np.tan(el)


def test_inverse_square_law():
    """At any place on straight rays, for a transmitter on the ground and above it, also at the zenith."""
    kilowatt = {"power_w": 1e3, "gain": 1.64}
    rays = trace_focused(VACUUM, 5e6, [1.0, 20.0, 70.0, 90.0], [0.0, 123.0, 200.0, 300.0], **TX, **kilowatt, max_path_km=400.0)
    rays += trace_focused(VACUUM, 5e6, [-60.0, 0.0], 77.0, **TX, **kilowatt, tx_alt_km=100.0, max_path_km=400.0)
    for r in rays:
        distance = r.ray.ray_length_km[1:]
        assert r.area_km2_sr[1:] == pytest.approx(distance**2, rel=1e-7)
        s = 1640 / (4 * np.pi * (1e3 * distance) ** 2)
        assert r.e_v_m[1:] == pytest.approx(np.sqrt(2 * s * np.sqrt(si.mu_0 / si.epsilon_0)), rel=1e-7)
        assert free_space_field_v_m(distance, **kilowatt) == pytest.approx(r.e_v_m[1:], rel=1e-7)
        assert not r.caustics.any() and not r.near_caustic.any() and np.isnan(r.e_v_m[0])
        assert r.phase_rad[-1] == pytest.approx(-2 * np.pi * 5e6 / si.c * 1e3 * distance[-1])


def test_quasi_parabolic_layer_in_closed_form():
    """Low and high rays of a layer whose range is known exactly."""
    layer, freq = QuasiParabolicLayer(), 14e6
    elevation = np.array([4.0, 10.0, 18.0, 28.0, 33.0, 35.0])
    for el in (10.0, 28.0):
        by_quadrature = bouguer(lambda h: float(layer.profile(np.array(h))[0]), freq, el, 300.0)[0]
        assert float(quasi_parabolic_range(mp.radians(el), freq, layer)) == pytest.approx(by_quadrature, rel=1e-8)
    rays = trace_focused(layer, freq, elevation, 60.0, **TX)
    signs = set()
    for el, r in zip(elevation, rays, strict=True):
        slope = float(mp.diff(lambda e: quasi_parabolic_range(e, freq, layer), mp.radians(el)))
        exact = layered_area(el, slope, float(quasi_parabolic_range(mp.radians(el), freq, layer)))
        assert abs(r.area_km2_sr[-1]) == pytest.approx(exact, rel=1e-4)
        # a high ray lands further away the higher it starts, and never crosses its neighbours
        assert r.caustics[-1] == (0 if slope > 0 else 1)
        signs.add(slope > 0)
    assert signs == {True, False}


def test_chapman_layer_against_quadrature():
    layer, freq = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50), 12e6
    for el in (8.0, 25.0):
        h = 1e-3
        near = [bouguer(lambda z: layer.profile(np.array(z))[0], freq, el + s, 300.0)[0] for s in (-h, 0.0, h)]
        (r,) = trace_focused(layer, freq, el, 10.0, **TX)
        assert abs(r.area_km2_sr[-1]) == pytest.approx(
            layered_area(el, (near[2] - near[0]) / np.radians(2 * h), near[1]), rel=1e-5
        )


def layered_area_near(layer, freq_hz, elevation_deg, h_deg):
    """Area at the ground from the derivative of Bouguer's integral, right to h^2 of the distance to penetration squared."""
    low, at, high = (
        bouguer(lambda z: layer.profile(np.array(z))[0], freq_hz, elevation_deg + s, 300.0)[0] for s in (-h_deg, 0.0, h_deg)
    )
    return layered_area(elevation_deg, (high - low) / np.radians(2 * h_deg), at)


def test_high_rays_near_penetration():
    """The landing point runs away as the logarithm of the angle to penetration: the neighbours must be much closer than that angle."""
    layer, freq = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50), 16e6
    radius = np.linspace(RE_KM + 280, RE_KM + 310, 300001)
    bent = radius**2 * (1 - layer.profile(radius - RE_KM)[0] / density_from_plasma_frequency_m3(freq))
    penetration = np.degrees(np.arccos(np.sqrt(bent.min()) / RE_KM))
    assert penetration == pytest.approx(29.949, abs=1e-3)
    below = np.array([1e-3, 0.01, 0.0201, 0.05, 0.1, 0.3, 1.0])
    rays = trace_focused(layer, freq, penetration - below, 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)
    exact = [layered_area_near(layer, freq, penetration - d, d / 200) for d in below]
    assert exact[2] == pytest.approx(3.9e8, rel=0.01)
    # the tolerance of the settings
    assert [r.area_km2_sr[-1] for r in rays] == pytest.approx(exact, rel=1e-3)
    assert all(r.caustics[-1] == 0 and not r.near_caustic[-1] and np.isfinite(r.e_v_m[-1]) for r in rays)


def test_a_high_ray_does_as_well_as_with_much_closer_neighbours():
    layer, near = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50), {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
    fine = load_parameters(overrides={"focusing.angle_step_rad": 1e-6})
    (ray,), (reference,) = (trace_focused(layer, 16e6, 29.9289, 90.0, **near, params=q) for q in (None, fine))
    assert reference.area_km2_sr[-1] == pytest.approx(3.913e8, rel=2e-3)
    assert ray.area_km2_sr[1:] == pytest.approx(reference.area_km2_sr[1:], rel=2e-3)
    assert (ray.caustics == reference.caustics).all() and (ray.near_caustic == reference.near_caustic).all()


def test_energy_inside_the_plasma():
    """Along a vertical ray in a layer the area is the square of the group path but for the round Earth, and E goes as n^(-1/2)."""
    layer = ChapmanLayer(peak_ne_m3=1e11, peak_km=110, scale_km=8)
    (r,) = trace_focused(layer, 6e6, 90.0, 0.0, **TX, stop_alt_km=110.0)
    n = np.sqrt(1 - layer.profile(r.ray.alt_km)[0] / density_from_plasma_frequency_m3(6e6))
    assert r.index == pytest.approx(n, abs=1e-9)
    assert r.area_km2_sr[-1] == pytest.approx(r.ray.group_path_km[-1] ** 2, rel=0.01)
    flux = n * r.e_v_m**2 * r.area_km2_sr
    assert flux[1:] == pytest.approx(flux[1], rel=1e-12)


def test_skip_distance_is_flagged_where_the_two_rays_merge():
    """The distance to the caustic is the phase between the two rays that land at one place, and no amplitude is infinite."""
    layer, freq = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50), 14e6
    elevation, equator = np.linspace(30.5, 34.5, 41), {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
    with pytest.warns(AccuracyWarning, match="near a caustic"):
        fan = trace_focused(layer, freq, elevation, 90.0, **equator)
    lon, phase_path, field, estimate = (
        np.array(v)
        for v in zip(
            *((r.ray.lon_deg[-1], r.ray.phase_path_km[-1], r.e_v_m[-1], r.caustic_phase_rad[-1]) for r in fan), strict=True
        )
    )
    near = np.array([r.near_caustic[-1] for r in fan])
    assert near[np.argmin(lon)] and not near[[0, -1]].any() and (near == (estimate < 3.0)).all()
    assert not np.isinf(field).any() and (np.isnan(field) == near).all()

    landing, path, log_estimate = (CubicSpline(elevation, v) for v in (lon, phase_path, np.log(estimate)))
    skip = landing.derivative().roots(extrapolate=False)[0]
    off = []
    for low in (31.5, 32.1):
        high = brentq(lambda e, at=low: landing(e) - landing(at), skip + 0.05, 34.5)
        apart = 2e3 * np.pi * freq / si.c * abs(path(high) - path(low))
        # of lowest order: too large on one side of the caustic, and too small on the other by about the same factor
        off.append(np.exp(0.5 * (log_estimate(low) + log_estimate(high))) / apart - 1)
    assert np.abs(off).max() < 0.01


def test_neighbours_that_penetrate():
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    # the last ray that lands
    low, width = 36.55, 0.01
    for _ in range(2):
        elevation = low + width * np.linspace(0, 1, 11)
        low = elevation[np.flatnonzero([r.landed for r in trace(layer, 14e6, elevation, 0.0, **TX, max_path_km=3000.0)])[-1]]
        width /= 10
    # at the usual step they penetrate, and closer ones are not allowed here
    usual = load_parameters(overrides={"focusing.min_angle_step_rad": 3e-4})
    with pytest.warns(AccuracyWarning, match="end in another way"):
        (r,) = trace_focused(layer, 14e6, low, 0.0, **TX, params=usual)
    assert np.isnan(r.e_v_m[-1]) and np.isnan(r.area_km2_sr[-1]) and np.isfinite(r.e_v_m[100])
    # closer ones land
    (r,) = trace_focused(layer, 14e6, low, 0.0, **TX)
    assert np.isfinite(r.area_km2_sr).all() and np.isfinite(r.e_v_m[-1])


def test_the_step_between_rays_does_not_matter():
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    areas = [
        trace_focused(layer, 12e6, 20.0, 0.0, **TX, params=load_parameters(overrides={"focusing.angle_step_rad": s}))[
            0
        ].area_km2_sr[-1]
        for s in (1e-4, 3e-4, 1e-3)
    ]
    assert np.ptp(areas) < 2e-5 * abs(areas[1])


def test_bad_arguments():
    assert trace_focused(VACUUM, 5e6, [], 0.0, **TX) == []
    for options, match in (
        ({"power_w": 0.0}, "power_w"),
        ({"gain": -1.0}, "gain must be"),
        ({"gain": [1.0, 2.0]}, "broadcast"),
    ):
        with pytest.raises(InputError, match=match):
            trace_focused(VACUUM, 5e6, [10.0, 20.0, 30.0], 0.0, **TX, **options, max_path_km=50.0)
    # a wider fan would go into the ground here
    (low,) = trace_focused(VACUUM, 5e6, 0.03, 0.0, **TX, max_path_km=50.0)
    assert low.area_km2_sr[1:] == pytest.approx(low.ray.ray_length_km[1:] ** 2, rel=1e-7)
    with pytest.raises(InputError, match="into the ground"):
        trace_focused(VACUUM, 5e6, 0.001, 0.0, **TX, max_path_km=50.0)
    with pytest.raises(ConfigError, match="angle_step_rad"):
        trace_focused(VACUUM, 5e6, 10.0, 0.0, **TX, params=load_parameters(overrides={"focusing.angle_step_rad": 0.5}))
    for bad in ({"focusing.min_angle_step_rad": 0.0}, {"focusing.max_area_error": 1.0}):
        with pytest.raises(ConfigError, match="max_area_error"):
            trace_focused(VACUUM, 5e6, 10.0, 0.0, **TX, params=load_parameters(overrides=bad))
