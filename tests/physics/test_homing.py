# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Homing: rays launched forwards must be found again, all of them, and none where there are none."""

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState
from skymamba.errors import AccuracyWarning, ConfigError, ConvergenceError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, PerturbedMedium, UniformMedium
from skymamba.parameters import default_parameters, load_parameters
from skymamba.raytrace._geometry import great_circle
from skymamba.raytrace.homing import home
from skymamba.raytrace.ray3d import trace, trace_one

from .test_ray3d_gradients import LAT0, LON0, Waves, ground_distance_km
from .test_ray3d_layers import QuasiParabolicLayer, quasi_parabolic

TX = {"tx_lat_deg": LAT0, "tx_lon_deg": LON0}
LAYER = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)


def east_of_equator(distance_km):
    """Receiver at a known distance along the equator from (0, 0)."""
    return {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0, "rx_lat_deg": 0.0, "rx_lon_deg": np.degrees(distance_km / RE_KM)}


@pytest.mark.parametrize(("freq", "elevation", "azimuth"), [(9e6, 33.37, 141.3), (5e6, 71.21, 20.7), (14e6, 11.83, 262.9)])
def test_a_launched_ray_is_found_again(freq, elevation, azimuth):
    medium = Waves()
    ray = trace_one(medium, freq, elevation, azimuth, **TX)
    rx = {"rx_lat_deg": ray.lat_deg[-1], "rx_lon_deg": ray.lon_deg[-1]}
    bearing = great_circle(LAT0, LON0, *rx.values())[1]
    fan = bearing + np.linspace(-5, 5, 7)
    assert np.abs(fan - azimuth).min() > 0.01  # the fan does not hold the answer
    found = home(medium, freq, **TX, **rx, tol_km=1e-4, azimuth_half_width_deg=5.0)
    errors = [np.hypot(h.elevation_deg - elevation, (h.azimuth_deg - azimuth) * np.cos(np.radians(elevation))) for h in found]
    assert min(errors) < 1e-4
    for h in found:
        assert h.miss_km <= 1e-4
        assert (
            ground_distance_km(h.ray.lat_deg[-1], h.ray.lon_deg[-1], **{"lat2": rx["rx_lat_deg"], "lon2": rx["rx_lon_deg"]})
            < 1e-4
        )
        assert (h.ray.meta["elevation_deg"], h.ray.meta["azimuth_deg"]) == (h.elevation_deg, h.azimuth_deg)


def closed_form_elevations(layer, freq, distance_km):
    """Low and high ray of a quasi-parabolic layer: the range falls to the skip distance and then grows up to penetration."""

    def distance(e):
        return quasi_parabolic(freq, layer.fc_hz, e, layer.peak_km, layer.half_thickness_km)[0]

    # penetration: the level ray at the height where n r is smallest
    r = np.linspace(RE_KM + 200, RE_KM + 300, 200001)
    n2 = 1 - (layer.fc_hz / freq) ** 2 * (1 - ((r - RE_KM - 300) / 100) ** 2 * ((RE_KM + 200) / r) ** 2)
    top = np.degrees(np.arccos((r * np.sqrt(n2)).min() / RE_KM))
    skip = minimize_scalar(distance, bounds=(5.0, top - 1e-3), method="bounded", options={"xatol": 1e-9}).x
    return [brentq(lambda e: distance(e) - distance_km, a, b, xtol=1e-12) for a, b in ((1.0, skip), (skip, top - 1e-9))]


@pytest.mark.parametrize("distance", [1190.0, 1200.0, 1300.0, 1800.0, 2200.0])
def test_low_and_high_rays_of_a_quasi_parabolic_layer(distance):
    layer = QuasiParabolicLayer()
    expected = closed_form_elevations(layer, 14e6, distance)
    found = home(layer, 14e6, **east_of_equator(distance))
    assert len(found) == 2
    np.testing.assert_allclose([h.elevation_deg for h in found], expected, atol=2e-3)
    np.testing.assert_allclose([h.azimuth_deg for h in found], 90.0, atol=1e-3)
    assert found[0].ray.group_path_km[-1] < found[1].ray.group_path_km[-1]


@pytest.mark.slow
def test_the_sharpest_high_rays_need_a_finer_search():
    """At 2500 km the high ray leaves 1.2e-4 deg below penetration, where the range changes by a million km per degree.

    That is beyond the documented limit of the default search (50 km within 2.4e-4 deg), and in reach of a finer one.
    """
    layer, kw = QuasiParabolicLayer(), east_of_equator(2500.0) | {"max_elevation_deg": 35.0}
    low, high = closed_form_elevations(layer, 14e6, 2500.0)
    assert [h.elevation_deg for h in home(layer, 14e6, **kw)] == pytest.approx([low], abs=2e-3)
    finer = load_parameters(overrides={"homing.finest_step_deg": 1e-6})
    found = home(layer, 14e6, params=finer, tol_km=1e-3, **kw)
    np.testing.assert_allclose([h.elevation_deg for h in found], [low, high], atol=2e-5)


def test_skip_distance_is_sharp():
    """Just inside the skip distance there is nothing, just outside there are two rays, although the fan is 1 degree wide."""
    layer = QuasiParabolicLayer()
    el = np.linspace(5, 40, 20001)
    with np.errstate(invalid="ignore", divide="ignore"):
        skip = np.nanmin(quasi_parabolic(14e6, layer.fc_hz, el, layer.peak_km, layer.half_thickness_km)[0])
    assert home(layer, 14e6, **east_of_equator(skip - 1.0)) == []
    assert len(home(layer, 14e6, **east_of_equator(skip + 1.0))) == 2


def test_no_ray_gives_an_empty_list():
    assert home(LAYER, 14e6, **east_of_equator(300.0)) == []
    assert home(UniformMedium(), 5e6, **east_of_equator(300.0)) == []


def test_rays_by_two_layers():
    """An E layer below the F layer: at 6 MHz and 1000 km both reflect."""

    class Two:
        layers = (LAYER, EpsteinLayer(peak_ne_m3=2e11, peak_km=110.0, scale_km=5.0))

        def state(self, lat, lon, alt, time_s=0.0):
            a, b = (m.state(lat, lon, alt, time_s) for m in self.layers)
            return type(a)(a.ne_m3 + b.ne_m3, a.grad_ne_m3_km + b.grad_ne_m3_km, a.dne_dt_m3_s)

    found = home(Two(), 9e6, **east_of_equator(1000.0))
    apex = [h.ray.alt_km.max() for h in found]
    assert sum(a < 112 for a in apex) >= 1
    assert sum(a > 150 for a in apex) >= 1
    # nothing is missed that a dense fan can see
    dense = trace(Two(), 9e6, np.arange(1.0, 60.0, 0.02), 90.0, tx_lat_deg=0, tx_lon_deg=0)
    x = np.array([np.radians(r.lon_deg[-1]) * RE_KM - 1000.0 if r.landed else np.nan for r in dense])
    crossings = np.sum((x[:-1] * x[1:] < 0) & (np.abs(np.diff(x)) < 100))
    assert len(found) >= crossings


def test_echo_straight_back_from_a_tilted_layer():
    """Transmitter and receiver together: the ray leaves off the vertical, towards the tilt, and returns on itself."""
    found = home(Waves(), 6e6, **TX, rx_lat_deg=LAT0, rx_lon_deg=LON0, tol_km=1e-3)
    assert found
    for h in found:
        back = -h.ray.direction[-1]
        if np.allclose(back, h.ray.direction[0], atol=1e-4):
            assert 0.1 < 90.0 - h.elevation_deg < 30.0
            break
    else:
        pytest.fail("no ray returns on itself")


def _hopeless():
    """One Newton step only: candidates cannot converge to a millimetre."""
    return load_parameters(overrides={"homing.max_iterations": 1})


def test_failure_to_converge_is_reported():
    kw = {**TX, "rx_lat_deg": LAT0 + 6, "rx_lon_deg": LON0 + 3, "tol_km": 1e-6, "params": _hopeless()}
    with pytest.warns(AccuracyWarning, match="did not converge"):
        assert home(Waves(), 9e6, **kw) == []
    with pytest.raises(ConvergenceError, match="candidates"):
        home(Waves(), 9e6, **kw, strict=True)


def test_time_reaches_the_medium_and_the_transmitter_may_be_above_the_ground():
    seen = set()

    class Watch(ChapmanLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            seen.add(time_s)
            return super().state(lat_deg, lon_deg, alt_km, time_s)

    found = home(Watch(), 9e6, **east_of_equator(900.0), tx_alt_km=10.0, time_s=77.0)
    assert found
    assert seen == {77.0}
    assert found[0].ray.alt_km[0] == pytest.approx(10.0)


def test_parameters_change_the_search():
    kw = east_of_equator(900.0) | {"max_elevation_deg": 65.0}
    assert home(LAYER, 9e6, **kw)
    high = load_parameters(overrides={"homing.min_elevation_deg": 60.0})
    assert home(LAYER, 9e6, params=high, **kw) == []
    assert home(LAYER, 9e6, params=high, min_elevation_deg=1.0, **kw)  # the argument wins
    loose = load_parameters(overrides={"ray3d.max_step_km": 3.0})
    assert home(LAYER, 9e6, params=loose, **kw)[0].ray.meta["settings"]["max_step_km"] == 3.0
    from dataclasses import fields

    from skymamba.raytrace.homing import _Search

    assert {f.name for f in fields(_Search)} == {p.name for p in default_parameters().params() if p.section == "homing"}


@pytest.mark.parametrize(
    "bad",
    [
        {"rx_lat_deg": 95.0},
        {"rx_lon_deg": np.nan},
        {"min_elevation_deg": 50.0, "max_elevation_deg": 40.0},
        {"max_elevation_deg": 91.0},
        {"elevation_step_deg": 0.0},
        {"tol_km": -1.0},
        {"azimuth_half_width_deg": 0.0},
        {"azimuth_half_width_deg": 181.0},
        {"freq_hz": -1.0},
    ],
)
def test_bad_inputs(bad):
    with pytest.raises(InputError):
        home(LAYER, **({"freq_hz": 9e6} | east_of_equator(900.0) | bad))


def test_a_bad_setting_is_a_config_error():
    with pytest.raises(ConfigError):
        home(LAYER, 9e6, params=load_parameters(overrides={"homing.max_gap_km": -1.0}), **east_of_equator(900.0))


def test_a_medium_without_structures_is_the_same_medium():
    a = home(LAYER, 9e6, **east_of_equator(900.0))
    b = home(PerturbedMedium(LAYER, []), 9e6, **east_of_equator(900.0))
    assert [h.elevation_deg for h in a] == [h.elevation_deg for h in b]


class SideWave:
    """Chapman layer times 1 + amplitude cos(2 pi (s / 60 km + (h - 300) / 250)), s along an azimuth: it focuses rays sideways."""

    lat0, lon0 = 20.0, -70.0

    def __init__(self, amplitude=0.3, wavelength_km=60.0, azimuth_deg=150.0):
        self.amplitude, self.wavelength, self.azimuth = amplitude, wavelength_km, azimuth_deg

    def factor(self, s, alt_km):
        """Factor on the density, and its derivatives with s and with height."""
        k, kz = 2 * np.pi / self.wavelength, 2 * np.pi / 250.0
        phase = k * s + kz * (alt_km - 300.0)
        slope = -self.amplitude * np.sin(phase)
        return 1 + self.amplitude * np.cos(phase), k * slope, kz * slope

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = LAYER.state(lat_deg, lon_deg, alt_km)
        la, dl, la0 = np.radians(lat_deg), np.radians(lon_deg) - np.radians(self.lon0), np.radians(self.lat0)
        r = RE_KM + np.asarray(alt_km)
        # s = R (u . t), u the unit vector to the point and t the horizontal direction at the origin
        se, sn = np.sin(np.radians(self.azimuth)), np.cos(np.radians(self.azimuth))
        east = np.cos(la) * np.sin(dl)
        north = np.sin(la) * np.cos(la0) - np.cos(la) * np.sin(la0) * np.cos(dl)
        factor, by_s, by_height = self.factor(RE_KM * (se * east + sn * north), alt_km)
        ds_east = RE_KM / r * (se * np.cos(dl) + sn * np.sin(la0) * np.sin(dl))
        ds_north = (
            RE_KM / r * (-se * np.sin(la) * np.sin(dl) + sn * (np.cos(la) * np.cos(la0) + np.sin(la) * np.sin(la0) * np.cos(dl)))
        )
        slope = np.stack([by_s * ds_east, by_s * ds_north, by_height], -1)
        return MediumState(m.ne_m3 * factor, m.grad_ne_m3_km * factor[..., None] + m.ne_m3[..., None] * slope, 0 * m.ne_m3)


class Bubble(SideWave):
    """Chapman layer with a tenth of the density between s = 210 and 290 km, eastwards, and walls of 10 km."""

    def __init__(self):
        super().__init__(azimuth_deg=90.0)

    def factor(self, s, alt_km):
        a = 10.0 / 2.2
        t1, t2 = np.tanh((s - 210.0) / a), np.tanh((s - 290.0) / a)
        return 1 - 0.45 * (t1 - t2), -0.45 * (t2**2 - t1**2) / a, 0 * alt_km


def at_distance(distance_km, azimuth_deg, lat0=20.0, lon0=-70.0):
    a, c, p = np.radians(azimuth_deg), distance_km / RE_KM, np.radians(lat0)
    lat = np.arcsin(np.sin(p) * np.cos(c) + np.cos(p) * np.sin(c) * np.cos(a))
    lon = np.radians(lon0) + np.arctan2(np.sin(a) * np.sin(c) * np.cos(p), np.cos(c) - np.sin(p) * np.sin(lat))
    return {"tx_lat_deg": lat0, "tx_lon_deg": lon0, "rx_lat_deg": np.degrees(lat), "rx_lon_deg": np.degrees(lon)}


@pytest.mark.parametrize(
    "fan", [{"min_elevation_deg": 12.0, "max_elevation_deg": 20.0}, pytest.param({}, marks=pytest.mark.slow)]
)
def test_rays_focused_sideways_are_all_found(fan):
    """Reference: a search by another program (its own integrator, 81 by 161 directions) found these three inside the fan."""
    found = home(SideWave(), 9e6, **at_distance(1300.0, 60.0), **fan)
    got = np.array([(h.elevation_deg, h.azimuth_deg) for h in found])
    for expected in ((15.1785, 62.233), (15.3086, 57.082), (16.6003, 59.116)):
        assert np.abs(got - expected).max(axis=1).min() < 2e-3, expected


@pytest.mark.slow
@pytest.mark.parametrize(
    ("wavelength", "amplitude", "freq", "distance", "expected"),
    [
        (100.0, 0.2, 9e6, 1300.0, [(15.3818, 62.584), (15.7531, 56.279), (16.3057, 58.533)]),
        (100.0, 0.2, 9e6, 1700.0, [(9.9359, 62.013), (10.1658, 57.347), (10.5183, 59.140)]),
        (150.0, 0.2, 9e6, 1500.0, [(12.5041, 62.002)]),
        (80.0, 0.1, 9e6, 1500.0, [(12.4873, 61.654), (12.6971, 57.885), (12.8239, 58.958)]),
    ],
)
def test_sideways_waves_of_other_lengths(wavelength, amplitude, freq, distance, expected):
    """Reference: the same independent search."""
    found = home(SideWave(amplitude, wavelength), freq, **at_distance(distance, 60.0))
    assert len(found) == len(expected)
    np.testing.assert_allclose([(h.elevation_deg, h.azimuth_deg) for h in found], expected, atol=2e-3)


@pytest.mark.slow
def test_rays_through_a_bubble_in_the_plane_of_the_great_circle():
    """Reference: the same independent program. The range swings to the receiver and back within 0.1 deg."""
    found = home(Bubble(), 6e6, **at_distance(500.0, 90.0), min_elevation_deg=37.0, max_elevation_deg=38.0)
    got = np.array([(h.elevation_deg, h.azimuth_deg) for h in found])
    for elevation in (37.0270, 37.4101, 37.4428):
        assert np.abs(got - (elevation, 90.0)).max(axis=1).min() < 2e-3, elevation


@pytest.mark.slow
def test_a_sharp_high_ray_off_the_great_circle_needs_a_finer_search():
    """Reference: the same independent program. The range of this ray changes by 3000 km per degree."""

    class Moving(SideWave):
        def factor(self, s, alt_km):  # 300 s later at 0.15 km/s
            return super().factor(s - 45.0, alt_km)

    finer = load_parameters(overrides={"homing.finest_tilted_step_deg": 1e-3})
    fan = {"min_elevation_deg": 44.0, "max_elevation_deg": 47.0}
    found = home(Moving(0.2, 200.0, 40.0), 12e6, **at_distance(1200.0, 60.0), params=finer, **fan)
    got = np.array([(h.elevation_deg, h.azimuth_deg) for h in found])
    assert np.abs(got - (45.7661, 59.364)).max(axis=1).min() < 2e-3


def test_only_the_doubtful_directions_are_shot_again(monkeypatch):
    """The refinement near a skip distance or penetration must not repeat the whole fan."""
    from skymamba.raytrace import homing

    counts = []
    launch = homing.launch
    monkeypatch.setattr(homing, "launch", lambda m, s, d, *a, **k: counts.append(len(d)) or launch(m, s, d, *a, **k))
    assert home(Waves(), 9e6, **TX, rx_lat_deg=LAT0 + 6, rx_lon_deg=LON0 + 3)
    assert sum(counts[1:]) < 3 * counts[0]


def test_an_elevated_transmitter_also_sees_the_receiver_directly():
    distance, alt = 200.0, 20.0
    found = home(LAYER, 6e6, **east_of_equator(distance), tx_alt_km=alt, tol_km=1e-4)
    # line of sight: depression angle of the chord from the transmitter
    a = distance / RE_KM
    down = np.degrees(np.arctan2(RE_KM * np.cos(a) - RE_KM - alt, RE_KM * np.sin(a)))
    direct = [h for h in found if h.elevation_deg < 0]
    assert len(direct) == 1
    assert direct[0].elevation_deg == pytest.approx(down, abs=1e-4)
    chord = np.sqrt(RE_KM**2 + (RE_KM + alt) ** 2 - 2 * RE_KM * (RE_KM + alt) * np.cos(a))
    assert direct[0].ray.group_path_km[-1] == pytest.approx(chord, abs=1e-3)
    assert any(h.ray.meta["apex_km"] > 150 for h in found)
    assert all(h.elevation_deg > 0 for h in home(LAYER, 6e6, **east_of_equator(distance), tx_alt_km=alt, min_elevation_deg=1.0))
    with pytest.raises(InputError):
        home(LAYER, 6e6, **east_of_equator(distance), min_elevation_deg=-5.0)
