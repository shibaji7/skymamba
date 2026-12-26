# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""3D rays: free space, how a ray ends, inputs and settings."""

import time
from dataclasses import replace

import numpy as np
import pytest
from scipy import constants as si
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, Mode, RayStatus
from skymamba.errors import AccuracyWarning, ConfigError, GridError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, UniformMedium
from skymamba.parameters import default_parameters, load_parameters
from skymamba.raytrace.ray3d import trace, trace_one

VACUUM = UniformMedium(top_km=50000.0)
LAYER = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)


def straight_line(lat0, lon0, elev, azim, s):
    """Points at distance s along a straight line, by textbook spherical trigonometry (no vectors): height, latitude, longitude."""
    e, a, p0 = np.radians(elev), np.radians(azim), np.radians(lat0)
    r = np.sqrt(RE_KM**2 + s**2 + 2 * RE_KM * s * np.sin(e))
    c = np.arctan2(s * np.cos(e), RE_KM + s * np.sin(e))  # angle at the centre
    lat = np.arcsin(np.clip(np.sin(p0) * np.cos(c) + np.cos(p0) * np.sin(c) * np.cos(a), -1, 1))
    lon = np.radians(lon0) + np.arctan2(np.sin(a) * np.sin(c) * np.cos(p0), np.cos(c) - np.sin(p0) * np.sin(lat))
    if lat0 == 90.0:  # every direction is south: azimuth 0 points to longitude lon0 + 180, azimuth 90 to lon0 + 90
        lon = np.full_like(r, np.radians(lon0 + 180.0 - azim))
    return r - RE_KM, np.degrees(lat), np.degrees(lon)


def distance_km(lat1, lon1, alt1, lat2, lon2, alt2):
    def xyz(lat, lon, alt):
        la, lo, r = np.radians(lat), np.radians(lon), RE_KM + alt
        return np.stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)])

    return np.linalg.norm(xyz(lat1, lon1, alt1) - xyz(lat2, lon2, alt2), axis=0)


@pytest.mark.parametrize("lat", [0.0, 45.0, -38.0, 89.95, -89.95, 90.0])
def test_vacuum_rays_are_straight(lat):
    azimuths = np.arange(0.0, 360.0, 15.0)
    for elev in (0.5, 30.0, 90.0):
        rays = trace(VACUUM, 5e6, elev, azimuths, tx_lat_deg=lat, tx_lon_deg=170.0, max_path_km=3000.0)
        for az, ray in zip(azimuths, rays, strict=True):
            alt, la, lo = straight_line(lat, 170.0, elev, az, ray.group_path_km)
            assert distance_km(ray.lat_deg, ray.lon_deg, ray.alt_km, la, lo, alt).max() < 1e-3
            assert ray.status is RayStatus.MAX_LENGTH
            assert ray.group_path_km[-1] == pytest.approx(3000.0, abs=1e-9)
            np.testing.assert_allclose(ray.phase_path_km, ray.group_path_km, atol=1e-8)
            np.testing.assert_allclose(ray.ray_length_km, ray.group_path_km, atol=1e-8)


def test_a_path_across_the_date_line_does_not_jump():
    for lon0 in (179.0, 359.0):
        ray = trace_one(VACUUM, 5e6, 5.0, 90.0, tx_lat_deg=0, tx_lon_deg=lon0, max_path_km=1000.0)
        assert ray.lon_deg[0] == pytest.approx(lon0)
        assert np.all(np.diff(ray.lon_deg) > 0)
        assert ray.lon_deg[-1] < lon0 + 10


def test_launch_and_order_of_the_rays():
    rays = trace(LAYER, 5e6, [[10.0], [20.0]], [0.0, 90.0, 180.0], tx_lat_deg=40, tx_lon_deg=-80)
    assert [(r.meta["elevation_deg"], r.meta["azimuth_deg"]) for r in rays] == [(e, a) for e in (10, 20) for a in (0, 90, 180)]
    for r in rays:
        e, a = np.radians(r.meta["elevation_deg"]), np.radians(r.meta["azimuth_deg"])
        np.testing.assert_allclose(r.direction[0], [np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], atol=1e-14)
        assert r.mode is Mode.ISOTROPIC
        assert r.status is RayStatus.GROUND
        assert r.landed
        assert abs(r.alt_km[-1]) < 1e-6
        assert np.all(np.diff(r.group_path_km) > 0)
        assert r.phase_path_km[-1] < r.ray_length_km[-1] < r.group_path_km[-1]
        np.testing.assert_allclose(np.linalg.norm(r.direction, axis=1), 1.0, atol=1e-14)


def test_batch_and_single_rays_agree():
    batch = trace(LAYER, 8e6, [15.0, 30.0, 44.0], 77.0, tx_lat_deg=40, tx_lon_deg=-80)
    for ray in batch:
        one = trace_one(LAYER, 8e6, ray.meta["elevation_deg"], 77.0, tx_lat_deg=40, tx_lon_deg=-80)
        np.testing.assert_array_equal(one.alt_km, ray.alt_km)
        np.testing.assert_array_equal(one.phase_path_km, ray.phase_path_km)


class Box:
    """A layer that exists only near its centre: density is NaN outside the box, and above its top."""

    def __init__(self, layer, half_deg=2.0, top_km=600.0):
        self.layer, self.half, self.top = layer, half_deg, top_km

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        out = (np.abs(lat_deg) > self.half) | (np.abs(lon_deg) > self.half) | (np.asarray(alt_km) > self.top)
        return MediumState(np.where(out, np.nan, m.ne_m3), np.where(out[..., None], np.nan, m.grad_ne_m3_km), m.dne_dt_m3_s)


@pytest.mark.parametrize("azimuth", [0.0, 45.0, 90.0, 200.0, 270.0])
def test_leaving_through_a_side(azimuth):
    ray = trace_one(Box(LAYER), 5e6, 5.0, azimuth, tx_lat_deg=0, tx_lon_deg=0)
    assert ray.status is RayStatus.LEFT_GRID
    # the last point is inside, within a few metres of the side
    edge = 2.0 - max(abs(ray.lat_deg[-1]), abs(ray.lon_deg[-1]))
    assert 0 <= edge * 111.2 < 5e-3


@pytest.mark.parametrize(("elevation", "freq"), [(90.0, 12e6), (75.0, 15e6)])
def test_leaving_through_the_top(elevation, freq):
    ray = trace_one(Box(LAYER, half_deg=5.0), freq, elevation, 30.0, tx_lat_deg=0, tx_lon_deg=0)
    assert ray.status is RayStatus.PENETRATED
    assert 0 <= 600.0 - ray.alt_km[-1] < 5e-3


def test_a_nearly_level_ray_leaves_through_the_right_face():
    medium = Box(UniformMedium(), half_deg=5.0, top_km=30.0)
    # tangent ray from the ground: height 30 km after sqrt(2 R 30) = 618 km, further than the side at 5 deg = 556 km
    assert trace_one(medium, 5e6, 0.01, 90.0, tx_lat_deg=0, tx_lon_deg=0).status is RayStatus.LEFT_GRID
    assert trace_one(medium, 5e6, 0.01, 90.0, tx_lat_deg=0, tx_lon_deg=-4).status is RayStatus.PENETRATED


def test_stop_height_is_met_going_up_and_coming_down():
    up = trace_one(LAYER, 5e6, 40.0, 10.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=150.0)
    assert up.status is RayStatus.TARGET_HEIGHT
    assert up.alt_km[-1] == pytest.approx(150.0, abs=1e-6)
    assert up.direction[-1, 2] > 0
    down = trace_one(LAYER, 5e6, 40.0, 10.0, tx_lat_deg=0, tx_lon_deg=0, tx_alt_km=100.0, stop_alt_km=90.0)
    assert down.status is RayStatus.TARGET_HEIGHT
    assert down.alt_km[-1] == pytest.approx(90.0, abs=1e-6)
    assert down.direction[-1, 2] < 0


def test_stop_height_just_below_the_apex_is_not_missed():
    """The apex lies inside one step: the height is above the target only between two points of the path."""
    fine = trace_one(LAYER, 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, step_km=0.2)
    apex = fine.alt_km.max()
    for below in (1e-4, 1e-3, 1e-2):
        ray = trace_one(LAYER, 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=apex - below)
        assert ray.status is RayStatus.TARGET_HEIGHT
        assert ray.alt_km[-1] == pytest.approx(apex - below, abs=1e-6)
    above = trace_one(LAYER, 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=apex + 1e-3)
    assert above.status is RayStatus.GROUND


def test_a_jump_in_density_is_passed():
    """Uniform plasma above 100 km, with no gradient to feel: the solver must not stall."""

    class Jump:
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            alt = np.asarray(alt_km)
            return MediumState(np.where(alt > 100, 1e10, 0.0), np.zeros((*alt.shape, 3)), np.zeros(alt.shape))

    with pytest.warns(AccuracyWarning, match="gradient"):
        ray = trace_one(Jump(), 5e6, 50.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, max_path_km=500)
    assert ray.status is RayStatus.MAX_LENGTH
    assert ray.meta["dispersion_error"] > 1e-2  # the record says that density and gradient disagree
    calm = load_parameters(overrides={"ray3d.max_dispersion_error": 0.5})
    trace_one(Jump(), 5e6, 50.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, max_path_km=500, params=calm)  # no warning


def test_too_many_steps_is_a_failed_ray():
    params = load_parameters(overrides={"ray3d.max_steps": 10})
    ray = trace_one(LAYER, 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0, params=params)
    assert ray.status is RayStatus.FAILED
    assert "10 steps" in ray.meta["reason"]


@pytest.mark.parametrize(
    "bad",
    [
        {"freq_hz": 0.0},
        {"freq_hz": -5e6},
        {"freq_hz": np.nan},
        {"elevation_deg": 0.0},
        {"elevation_deg": 90.1},
        {"elevation_deg": [10.0, -1.0]},
        {"elevation_deg": np.nan},
        {"azimuth_deg": np.inf},
        {"elevation_deg": [1.0, 2.0], "azimuth_deg": [1.0, 2.0, 3.0]},
        {"tx_lat_deg": 91.0},
        {"tx_lon_deg": np.nan},
        {"tx_alt_km": -1.0},
        {"time_s": np.nan},
        {"max_path_km": 0.0},
        {"step_km": -1.0},
        {"tol": 0.0},
        {"stop_alt_km": 0.0},
        {"tx_alt_km": 80.0, "stop_alt_km": 80.0},
        {"tx_alt_km": 300.0},  # inside the plasma, above the cut-off
    ],
)
def test_bad_inputs(bad):
    good = {"freq_hz": 5e6, "elevation_deg": 30.0, "azimuth_deg": 0.0, "tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
    with pytest.raises(InputError):
        trace(LAYER, **(good | bad))


def test_not_a_medium_and_a_transmitter_outside_the_medium():
    with pytest.raises(InputError, match="Medium"):
        trace(object(), 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0)
    with pytest.raises(GridError):
        trace(Box(LAYER), 5e6, 30.0, 0.0, tx_lat_deg=10, tx_lon_deg=0)


def test_an_empty_fan_gives_an_empty_list():
    assert trace(LAYER, 5e6, [], 0.0, tx_lat_deg=0, tx_lon_deg=0) == []


def test_arguments_win_over_parameters_and_parameters_over_defaults():
    kw = {"tx_lat_deg": 0, "tx_lon_deg": 0}
    default = trace_one(LAYER, 5e6, 30.0, 0.0, **kw)
    params = load_parameters(overrides={"ray3d.max_step_km": 0.5, "ray3d.max_path_km": 300.0})
    changed = trace_one(LAYER, 5e6, 30.0, 0.0, params=params, **kw)
    assert default.status is RayStatus.GROUND
    assert changed.status is RayStatus.MAX_LENGTH
    assert changed.group_path_km[-1] == pytest.approx(300.0)
    assert np.diff(changed.group_path_km).max() <= 0.5 + 1e-9 < np.diff(default.group_path_km).max()
    argument = trace_one(LAYER, 5e6, 30.0, 0.0, params=params, max_path_km=200.0, **kw)
    assert argument.group_path_km[-1] == pytest.approx(200.0)
    assert argument.meta["settings"]["max_path_km"] == 200.0
    assert argument.meta["settings"]["max_step_km"] == 0.5
    assert default.meta["parameters"] == default_parameters().fingerprint() != changed.meta["parameters"]
    with pytest.raises(ConfigError):
        trace_one(LAYER, 5e6, 30.0, 0.0, params=load_parameters(overrides={"ray3d.tol_km": -1.0}), **kw)


def test_every_ray3d_parameter_changes_something():
    """A setting in the file that the code ignores would mislead the user."""
    names = {p.name for p in default_parameters().params() if p.section == "ray3d"}
    ray = trace_one(LAYER, 5e6, 30.0, 0.0, tx_lat_deg=0, tx_lon_deg=0)
    assert set(ray.meta["settings"]) == names


@pytest.mark.parametrize("medium", [LAYER, ParabolicLayer(), EpsteinLayer()])
def test_the_dispersion_relation_holds_along_the_ray(medium):
    ray = trace_one(medium, 6e6, 35.0, 20.0, tx_lat_deg=0, tx_lon_deg=0, max_path_km=2000)
    assert ray.meta["dispersion_error"] < 1e-7


def test_speed_of_a_large_fan(capsys):
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    rays = trace(LAYER, 10e6, rng.uniform(3, 60, 2000), rng.uniform(0, 360, 2000), tx_lat_deg=40, tx_lon_deg=0)
    ms = (time.perf_counter() - start) / len(rays) * 1e3
    with capsys.disabled():
        print(f"\nray3d: {ms:.2f} ms per ray in a fan of {len(rays)}")
    assert ms < 50


class Broken(ChapmanLayer):
    """A medium with a mistake above 200 km."""

    def __init__(self, what):
        super().__init__()
        object.__setattr__(self, "what", what)

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = super().state(lat_deg, lon_deg, alt_km, time_s)
        high = np.asarray(alt_km) > 200.0
        if self.what == "density":
            return replace(m, ne_m3=np.where(high, -m.ne_m3, m.ne_m3))
        return replace(m, grad_ne_m3_km=np.where(high[..., None], np.nan, m.grad_ne_m3_km))


@pytest.mark.parametrize(("what", "message"), [("density", "negative"), ("gradient", "gradient")])
def test_a_broken_medium_is_an_error_and_not_a_ray(what, message):
    with pytest.raises(InputError, match=message):
        trace_one(Broken(what), 5e6, 60.0, 0.0, tx_lat_deg=0, tx_lon_deg=0)


def test_rounding_below_zero_is_not_an_error():
    class Rounded(ChapmanLayer):
        def state(self, *args):
            m = super().state(*args)
            return replace(m, ne_m3=m.ne_m3 - 1.0)

    assert trace_one(Rounded(), 5e6, 60.0, 0.0, tx_lat_deg=0, tx_lon_deg=0).landed


def test_downward_rays_from_an_elevated_transmitter():
    alt = 20.0
    elevations = np.array([-90.0, -60.0, -10.0])
    for e, ray in zip(elevations, trace(LAYER, 5e6, elevations, 90.0, tx_lat_deg=0, tx_lon_deg=0, tx_alt_km=alt), strict=True):
        assert ray.status is RayStatus.GROUND
        # law of sines in the triangle centre, transmitter, landing point
        at_ground = np.arccos((RE_KM + alt) / RE_KM * np.cos(np.radians(e)))
        along = RE_KM * (np.radians(-e) - at_ground)
        assert np.radians(ray.lon_deg[-1]) * RE_KM == pytest.approx(along, abs=1e-3)
        assert ray.meta["apex_km"] == pytest.approx(alt)
    # just below the horizontal the ray misses the Earth, turns up and comes back from the layer
    assert trace_one(LAYER, 5e6, -1.0, 90.0, tx_lat_deg=0, tx_lon_deg=0, tx_alt_km=alt).meta["apex_km"] > 150
    level = trace_one(LAYER, 5e6, 0.0, 90.0, tx_lat_deg=0, tx_lon_deg=0, tx_alt_km=alt)
    assert level.meta["apex_km"] > 150
    for e in (0.0, -1.0):
        with pytest.raises(InputError):
            trace_one(LAYER, 5e6, e, 90.0, tx_lat_deg=0, tx_lon_deg=0)
    with pytest.raises(InputError):
        trace_one(LAYER, 5e6, -90.5, 90.0, tx_lat_deg=0, tx_lon_deg=0, tx_alt_km=alt)


@pytest.mark.parametrize(("given", "used"), [(179.0, 179.0), (350.0, 350.0), (540.0, 180.0), (-190.0, 170.0), (900.5, -179.5)])
def test_longitudes_stay_within_half_a_turn_of_the_transmitter(given, used):
    seen = []

    class Watch(ChapmanLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            seen.append(np.ravel(lon_deg))
            return super().state(lat_deg, lon_deg, alt_km, time_s)

    for ray in trace(Watch(), 5e6, 10.0, [80.0, 280.0], tx_lat_deg=70, tx_lon_deg=given):
        assert ray.lon_deg[0] == pytest.approx(used)
        assert np.abs(ray.lon_deg - used).max() <= 180.0
        assert ray.meta["tx_lon_deg"] == used
    assert np.abs(np.concatenate(seen) - used).max() <= 180.0


@pytest.mark.parametrize("elevation", [10.0, 45.0, 89.0, 90.0])
def test_apex_is_the_turning_height(elevation):
    """Turning point of Bouguer's rule n r = R cos(elevation), solved on the density alone."""
    k = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)
    b = RE_KM * np.cos(np.radians(elevation))
    h = brentq(lambda h: 1 - k * float(LAYER.profile(np.asarray(h))[0]) / 6e6**2 - (b / (RE_KM + h)) ** 2, 100, 300, xtol=1e-12)
    ray = trace_one(LAYER, 6e6, elevation, 0.0, tx_lat_deg=0, tx_lon_deg=0)
    assert ray.meta["apex_km"] == pytest.approx(h, abs=1e-5)
    assert trace_one(LAYER, 6e6, elevation, 0.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=120.0).meta["apex_km"] == pytest.approx(
        120.0
    )


def test_a_step_that_ends_on_the_stop_height_does_not_hide_it():
    """Steps of 1 km straight up end within rounding of whole kilometres: just below, on, or just above the target."""
    for elevation in (90.0, 89.9, 89.0):
        for target in (1.0, 57.0, 120.0):
            for shift in (0.0, 5e-9, -5e-9):
                ray = trace_one(
                    VACUUM, 5e6, elevation, 0.0, tx_lat_deg=0, tx_lon_deg=0, stop_alt_km=target + shift, max_path_km=300
                )
                assert ray.status is RayStatus.TARGET_HEIGHT
                assert ray.alt_km[-1] == pytest.approx(target, abs=1e-7)


def test_a_medium_may_answer_anything_where_a_ray_has_no_position():
    """Out of the top a stage of the step has no position (NaN). A density without a gradient there is not an error of the medium."""

    class ZeroAtNoPlace(ParabolicLayer):
        asked = False

        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            s = super().state(lat_deg, lon_deg, alt_km, time_s)
            nowhere = np.isnan(np.broadcast_to(alt_km, s.ne_m3.shape))
            type(self).asked |= bool(nowhere.any())
            return replace(
                s,
                ne_m3=np.where(nowhere, 0.0, s.ne_m3),
                grad_ne_m3_km=np.where(nowhere[..., None], np.nan, s.grad_ne_m3_km),
            )

    elevations = np.linspace(30.0, 90.0, 21)
    where = {"tx_lat_deg": 12.0, "tx_lon_deg": 77.0}
    rays = trace(ZeroAtNoPlace(peak_ne_m3=1e12, peak_km=300.0), 24e6, elevations, 30.0, **where)
    plain = trace(ParabolicLayer(peak_ne_m3=1e12, peak_km=300.0), 24e6, elevations, 30.0, **where)
    assert ZeroAtNoPlace.asked
    assert [r.status for r in rays] == [r.status for r in plain]
    assert all(np.array_equal(a.alt_km, b.alt_km) for a, b in zip(rays, plain, strict=True))
