# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Thin layers are never stepped over, whatever their edges: turning heights against Bouguer's rule."""

import numpy as np
import pytest
from scipy import constants as si
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, RayStatus, StructureState, ThinLayer
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, PerturbedMedium
from skymamba.parameters import load_parameters
from skymamba.raytrace.ray3d import trace, trace_one

K_HZ2_M3 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)
TX = {"tx_lat_deg": 20.0, "tx_lon_deg": -70.0}
ELEVATIONS = np.arange(2.0, 91.0)
FWHM = 2 * np.arccosh(np.sqrt(2))  # of sech^2, in units of its scale


def turning_height_km(profile, freq_hz, elevation_deg, bottom_km, peak_km):
    """Height below the peak where n r = b = R cos(elevation); None if the ray passes the peak."""
    b = RE_KM * np.cos(np.radians(elevation_deg))

    def q(h):
        return 1 - K_HZ2_M3 * float(profile(np.asarray(h))) / freq_hz**2 - (b / (RE_KM + h)) ** 2

    return brentq(q, bottom_km, peak_km, xtol=1e-12) if q(peak_km) < 0 else None


def check_turning(medium, profile, freq_hz, bottom_km, peak_km, **options):
    rays = trace(medium, freq_hz, ELEVATIONS, 60.0, **TX, max_path_km=6000.0, **options)
    expected = [turning_height_km(profile, freq_hz, e, bottom_km, peak_km) for e in ELEVATIONS]
    for e, ray, h in zip(ELEVATIONS, rays, expected, strict=True):
        if h is None:
            assert ray.alt_km.max() > peak_km, f"{e} deg should pass"
        else:
            assert ray.status is RayStatus.GROUND, f"{e} deg: {ray.status}"
            assert ray.meta["apex_km"] == pytest.approx(h, abs=1e-5), f"{e} deg"
    return [h is not None for h in expected]


@pytest.mark.parametrize("thickness_km", [0.4, 0.3, 0.1, 0.03])
def test_a_thin_parabolic_layer_reflects_every_ray(thickness_km):
    half = thickness_km / 2
    layer = ParabolicLayer(peak_ne_m3=1.5e12, peak_km=105.0, half_thickness_km=half)  # critical frequency 11 MHz
    assert all(check_turning(layer, lambda h: layer.profile(h)[0], 10e6, 105.0 - half, 105.0))


@pytest.mark.parametrize("fwhm_km", [0.3, 0.035, 0.03])
def test_a_thin_smooth_layer_reflects_the_low_rays_only(fwhm_km):
    layer = EpsteinLayer(peak_ne_m3=4.5e11, peak_km=105.0, scale_km=fwhm_km / FWHM)
    reflected = check_turning(layer, lambda h: layer.profile(h)[0], 10e6, 60.0, 105.0)
    assert any(reflected)
    assert not all(reflected)


class Sheet:
    """A structure that adds a parabolic layer and says where it is."""

    def __init__(self, layer):
        self.layer = layer

    def thin_layers(self):
        return self.layer.thin_layers()

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km)
        zero = np.zeros(m.ne_m3.shape)
        ne = np.nan_to_num(m.ne_m3)
        return StructureState(np.ones(ne.shape), 0 * m.grad_ne_m3_km, zero, ne, np.nan_to_num(m.grad_ne_m3_km), zero)


@pytest.mark.parametrize("thickness_km", [0.3, 0.03])
def test_a_thin_layer_under_an_f_region(thickness_km):
    f_region = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)
    sheet = ParabolicLayer(peak_ne_m3=1.5e12, peak_km=105.0, half_thickness_km=thickness_km / 2)
    medium = PerturbedMedium(f_region, [Sheet(sheet)])

    def profile(h):
        return f_region.profile(h)[0] + sheet.profile(h)[0]

    assert all(check_turning(medium, profile, 10e6, 105.0 - thickness_km / 2, 105.0))


def test_a_thin_layer_inside_the_f_region_and_nested_declarations():
    """A sheet at 250 km inside a Chapman layer, whose own declaration covers 150 to 800 km."""
    f_region = ChapmanLayer(peak_ne_m3=5e11, peak_km=300, scale_km=50)
    sheet = ParabolicLayer(peak_ne_m3=2e12, peak_km=250.0, half_thickness_km=0.02)
    medium = PerturbedMedium(f_region, [Sheet(sheet)])
    ray = trace_one(medium, 9e6, 80.0, 60.0, **TX)
    assert ray.status is RayStatus.GROUND
    assert 249.98 < ray.meta["apex_km"] < 250.0
    # overlapping declarations: the finest one counts
    twice = PerturbedMedium(medium, [Sheet(ParabolicLayer(peak_ne_m3=1e6, peak_km=250.0, half_thickness_km=5.0))])
    assert trace_one(twice, 9e6, 80.0, 60.0, **TX).meta["apex_km"] == pytest.approx(ray.meta["apex_km"], abs=1e-5)


def test_a_layer_is_met_from_above_and_from_inside():
    sheet = ParabolicLayer(peak_ne_m3=1.5e12, peak_km=105.0, half_thickness_km=0.015)
    medium = PerturbedMedium(ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50), [Sheet(sheet)])
    # between the two layers a ray is caught: it never reaches the ground, and never passes the sheet
    caught = trace(medium, 8e6, [5.0, 20.0, 45.0], 60.0, **TX, tx_alt_km=150.0, max_path_km=5000.0)
    assert {r.status for r in caught} == {RayStatus.MAX_LENGTH}
    assert min(r.alt_km.min() for r in caught) > 105.0
    down = trace(medium, 8e6, [-80.0, -45.0, -5.0], 60.0, **TX, tx_alt_km=106.0, max_path_km=3000.0)
    assert min(r.alt_km.min() for r in down) > 105.0
    inside = trace_one(medium, 14e6, 30.0, 60.0, **TX, tx_alt_km=105.01)
    assert inside.group_path_km.size > 10
    assert inside.meta["dispersion_error"] < 1e-6


def test_the_fraction_of_the_scale_is_a_parameter_and_a_silent_medium_keeps_the_general_step():
    """A medium that declares nothing is sampled at the general step: this is the documented limit."""

    class Silent:
        def __init__(self, medium):
            self.medium = medium

        def state(self, *args):
            return self.medium.state(*args)

    layer = EpsteinLayer(peak_ne_m3=1e9, peak_km=105.0, scale_km=2.0)

    def rises(medium, **changes):
        r = trace_one(medium, 1e8, 90.0, 0.0, **TX, params=load_parameters(overrides=changes), stop_alt_km=120.0)
        d = np.diff(r.alt_km)
        return d[(r.alt_km[:-1] > 99.0) & (r.alt_km[1:] < 111.0)].max()

    assert rises(Silent(layer)) == pytest.approx(1.0, rel=0.01)
    assert rises(layer) == pytest.approx(0.5, rel=1e-6)
    assert rises(layer, **{"ray3d.thin_layer_fraction": 0.05}) == pytest.approx(0.1, rel=1e-6)


def test_level_rays_do_not_become_slow():
    """The limit is on height: a ray that runs along a thin layer keeps its long steps."""

    class Declared(ChapmanLayer):
        def thin_layers(self):
            return (ThinLayer(40.0, 60.0, 0.02),)

    kw = {"tx_lat_deg": 0, "tx_lon_deg": 0, "tx_alt_km": 50.0, "max_path_km": 1000.0}
    level = trace_one(Declared(), 5e7, 1e-3, 0.0, **kw)
    # 1000 km of a tangent ray climb 78 km, 10 of them inside the range: 2000 steps of 5 m, and 5 km steps are 200
    first = level.group_path_km[level.alt_km < 50.02]
    assert np.diff(first).max() > 3.0


class Wall:
    """Free space with a wall across the way at longitude 0: X = peak sech^2(east / scale), or a parabola with sharp edges."""

    def __init__(self, peak_ne_m3, scale_km, sharp=False, bottom_km=90.0, top_km=110.0):
        self.peak, self.scale, self.sharp, self.range = peak_ne_m3, scale_km, sharp, (bottom_km, top_km)

    def thin_layers(self):
        return (ThinLayer(*self.range, np.inf, self.scale),)

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), lon_deg, alt_km)
        r = RE_KM + alt
        u = np.radians(lon) * 6471.0 / self.scale
        if self.sharp:
            f, df = np.where(np.abs(u) < 1, 1 - u**2, 0.0), np.where(np.abs(u) < 1, -2 * u, 0.0)
        else:
            v = np.clip(u, -300, 300)
            f, df = np.cosh(v) ** -2, -2 * np.tanh(v) / np.cosh(v) ** 2
        grad = np.zeros((*alt.shape, 3))
        grad[..., 0] = self.peak * df * 6471.0 / self.scale / (r * np.cos(np.radians(lat)))
        return MediumState(self.peak * f, grad, np.zeros(alt.shape))


WEST = {"tx_lat_deg": 0.0, "tx_lon_deg": -np.degrees(20.0 / 6471.0), "tx_alt_km": 100.0}  # 20 km from the wall
AZIMUTHS = np.linspace(60.0, 120.0, 41)  # the wall is met after 20 to 23 km: at every phase of the steps


@pytest.mark.parametrize("scale_km", [0.5, 0.05])
def test_a_wall_met_from_the_side_is_felt_by_every_level_ray(scale_km):
    """Weak wall narrower than a step: group minus phase path is int X dtau = 2 scale X0 / sin(azimuth) to first order."""
    x0 = K_HZ2_M3 * 1e9 / 1e7**2
    for ray in trace(Wall(1e9, scale_km), 1e7, [[-1.0], [0.0], [2.0]], AZIMUTHS, **WEST, max_path_km=30.0):
        delay = ray.group_path_km[-1] - ray.phase_path_km[-1]
        assert delay == pytest.approx(2 * scale_km * x0 / np.sin(np.radians(ray.meta["azimuth_deg"])), rel=0.01)


@pytest.mark.parametrize("scale_km", [0.5, 0.015])
def test_a_dense_wall_turns_level_rays_back(scale_km):
    wall = Wall(3e12, scale_km, sharp=True)  # critical frequency 15.5 MHz
    for ray in trace(wall, 1e7, [[-2.0], [0.0], [1.0]], AZIMUTHS, **WEST, max_path_km=30.0):
        assert -scale_km < np.radians(ray.lon_deg.max()) * 6471.0 < 0
        assert ray.direction[-1, 0] < 0


def test_a_wall_entered_from_below_by_a_shallow_ray():
    """The step that enters the declared heights must not run on through the wall just behind the edge."""
    climb = np.sin(np.radians(3.0))
    for after in (0.3, 0.7, 1.0, 1.5, 2.2, 3.1, 4.0):  # km from where the ray enters the heights to the wall
        below = (20.0 - after) * climb + 20.0**2 / (2 * 6471.0)
        rays = trace(
            Wall(3e12, 0.1, sharp=True), 1e7, 3.0, AZIMUTHS[::4], **(WEST | {"tx_alt_km": 90.0 - below}), max_path_km=30.0
        )
        assert max(r.lon_deg.max() for r in rays) < 0
