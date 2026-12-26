# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Soundings of the O and X waves, against a quadrature, the search in three dimensions, and reciprocity."""

import datetime
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from scipy import constants as si
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from skymamba.absorption import absorption_along_ray
from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, Mode
from skymamba.errors import AccuracyWarning, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.parameters import default_parameters
from skymamba.raytrace.homing import home
from skymamba.raytrace.magnetoionic import trace, trace_one
from skymamba.raytrace.multihop import ground_loss_db
from skymamba.sounding import Limit, coverage, muf, oblique_ionogram, skip_distance
from skymamba.sounding._aim import Aim
from skymamba.sounding._fan import Plane, hops_of
from skymamba.tools import geo

from .cases import to

X_HZ2 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)
Y_HZ = si.e / (2 * np.pi * si.m_e)
TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
PATH = TX | to(1000.0, 50.0)
EQUATOR = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0, "rx_lat_deg": 0.0, "rx_lon_deg": float(np.degrees(1000.0 / RE_KM))}
NORTHWARD_T = 4e-5


def layer(b_t=None, ne_m3=1e12):
    return ChapmanLayer(peak_ne_m3=ne_m3, peak_km=300.0, scale_km=50.0, b_enu_t=b_t)


class Wavy:
    """A layer with a wave of 10 percent across every path, in a dipole field: rays leave the great circle for both reasons."""

    dipole = DipoleField(datetime.datetime(2020, 1, 1))

    def thin_layers(self):
        return layer().thin_layers()

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        m = layer().state(lat, lon, alt)
        la, lo, r = np.radians(lat), np.radians(lon), RE_KM + alt
        f, slope = 1 + 0.1 * np.sin(20 * la + 15 * lo), 0.1 * np.cos(20 * la + 15 * lo)
        side = np.stack([15 * slope / (r * np.cos(la)), 20 * slope / r, 0 * r], axis=-1)
        grad = m.grad_ne_m3_km * f[..., None] + m.ne_m3[..., None] * side
        return MediumState(m.ne_m3 * f, grad, 0 * r, b_t=self.dipole.vector_t(lat, lon, alt))


def across_field_range_km(freq_hz, elevation_deg, field_t=NORTHWARD_T):
    """Ground range of an X ray across the field: its index does not depend on the direction, so Bouguer's law gives an integral."""
    y2 = (Y_HZ * field_t / freq_hz) ** 2

    def rn2(r):
        z = (r - RE_KM - 300.0) / 50.0
        x = X_HZ2 * 1e12 * np.exp(0.5 * (1 - z - np.exp(-z))) / freq_hz**2
        return r**2 * (1 - x * (1 - x) / (1 - x - y2))

    level = (RE_KM * np.cos(np.radians(elevation_deg))) ** 2
    heights = RE_KM + np.arange(60.0, 300.0, 0.5)
    values = np.array([rn2(r) - level for r in heights])
    if (values > 0).all():
        return np.inf
    k = int(np.argmax(values <= 0))
    top = brentq(lambda r: rn2(r) - level, heights[k - 1], heights[k], xtol=1e-10)
    # r = top - s^2 takes the singularity at the turning point away
    each = quad(
        lambda s: 2 * s / ((top - s * s) * np.sqrt(max(rn2(top - s * s) - level, 1e-300))),
        1e-6,
        np.sqrt(top - RE_KM),
        limit=400,
        epsrel=1e-8,
    )[0]
    return 2 * RE_KM * np.sqrt(level) * each


def test_across_the_field_the_o_wave_does_not_feel_it():
    o, free = muf(layer((0.0, NORTHWARD_T, 0.0)), mode="O", **EQUATOR), muf(layer(), **EQUATOR)
    assert o.freq_hz == pytest.approx(free.freq_hz, rel=2e-5)
    assert o.ray.mode is Mode.O
    assert o.limit == free.limit


def test_across_the_field_the_x_wave_has_the_muf_of_the_quadrature():
    found = muf(layer((0.0, NORTHWARD_T, 0.0)), mode="X", **EQUATOR)

    def beyond(freq_hz):
        near = found.elevation_deg
        best = minimize_scalar(lambda el: across_field_range_km(freq_hz, el), bounds=(near - 3, near + 3), method="bounded")
        return best.fun - 1000.0

    expected = brentq(beyond, 0.995 * found.freq_hz, 1.005 * found.freq_hz, xtol=10.0)
    assert found.freq_hz == pytest.approx(expected, rel=2e-5)
    assert found.freq_hz > 1.004 * muf(layer(), **EQUATOR).freq_hz


@pytest.mark.parametrize("mode", ["O", "X"])
def test_a_field_that_goes_to_zero_gives_the_rays_without_it(mode):
    freqs = [7e6, 13e6]
    free, weak = oblique_ionogram(layer(), freqs, **PATH), oblique_ionogram(layer((0, 1e-10, -1e-10)), freqs, mode=mode, **PATH)
    assert list(weak["branch"]) == list(free["branch"])
    np.testing.assert_allclose(weak["elevation_deg"], free["elevation_deg"], atol=1e-3)
    np.testing.assert_allclose(weak["group_path_km"], free["group_path_km"], atol=0.05)


@pytest.mark.parametrize(
    ("mode", "distance_km"), [("O", 30.0), ("X", 100.0), *(pytest.param(m, 1000.0, marks=pytest.mark.slow) for m in "OX")]
)
def test_rays_are_those_of_the_search_in_three_dimensions(mode, distance_km):
    path = TX | to(distance_km, 50.0)
    freqs = [9e6, 13e6] if distance_km > 500 else [5e6, 8e6]
    table = oblique_ionogram(Wavy(), freqs, mode=mode, **path)
    assert table.meta["mode"] == mode
    for f in freqs:
        expected = home(Wavy(), f, mode=Mode(mode), **path)
        assert expected
        for h in expected:
            mine = np.flatnonzero(table["freq_hz"] == f)
            k = mine[np.argmin(np.abs(table["elevation_deg"][mine] - h.elevation_deg))]
            assert table["elevation_deg"][k] == pytest.approx(h.elevation_deg, abs=2e-3)
            assert np.sin(np.radians(table["azimuth_deg"][k] - h.azimuth_deg)) * np.cos(
                np.radians(h.elevation_deg)
            ) == pytest.approx(0.0, abs=5e-5)
            assert table["group_path_km"][k] == pytest.approx(h.ray.group_path_km[-1], abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["O", "X"])
def test_the_muf_is_the_last_frequency_that_arrives_and_the_same_on_the_way_back(mode):
    found = muf(Wavy(), mode=mode, **PATH)
    below, above = (home(Wavy(), k * found.freq_hz, mode=Mode(mode), **PATH) for k in (0.998, 1.002))
    assert len(below) == 2
    assert not above
    # a wave with the opposite normal has the same index, so the way back has the same MUF
    back = {a + c: PATH[b + c] for a, b in (("tx", "rx"), ("rx", "tx")) for c in ("_lat_deg", "_lon_deg")}
    assert muf(Wavy(), mode=mode, **back).freq_hz == pytest.approx(found.freq_hz, rel=2e-5)


@pytest.mark.parametrize("mode", ["O", "X"])
def test_the_skip_distance_across_the_field(mode):
    """O does not feel the field there, and X has the shortest range of the quadrature."""
    at = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
    found = skip_distance(layer((0.0, NORTHWARD_T, 0.0)), 14e6, 90.0, mode=mode, **at)
    assert (found.limit, found.ray.mode) == (Limit.MERGE, Mode(mode))
    if mode == "O":
        expected = skip_distance(layer(), 14e6, 90.0, **at).distance_km
    else:
        near = found.elevation_deg
        expected = minimize_scalar(lambda el: across_field_range_km(14e6, el), bounds=(near - 3, near + 3), method="bounded").fun
    assert found.distance_km == pytest.approx(expected, abs=0.02)  # sounding.tol_km is 0.01


@pytest.mark.parametrize("mode", ["O", pytest.param("X", marks=pytest.mark.slow)])
def test_rays_arrive_just_beyond_the_skip_distance_and_not_before_it(mode):
    found = skip_distance(Wavy(), 14e6, 50.0, mode=mode, **TX)
    before, beyond = (home(Wavy(), 14e6, mode=Mode(mode), **TX, **to(k * found.distance_km, 50.0)) for k in (0.998, 1.002))
    assert not before
    assert len(beyond) == 2
    lower, upper = sorted(h.elevation_deg for h in beyond)
    assert lower < found.elevation_deg < upper


@pytest.mark.parametrize("azimuth_deg", [0.0, 50.0, 180.0, 230.0])
def test_no_skip_zone_where_the_wave_straight_up_comes_back(azimuth_deg):
    found = skip_distance(Wavy(), 7e6, azimuth_deg, mode="O", **TX)
    assert (found.distance_km, found.limit) == (0.0, Limit.VERTICAL)


@pytest.mark.parametrize("mode", ["O", "X"])
def test_coverage_is_where_the_rays_of_the_tracer_land(mode):
    elevation = np.array([20.0, 35.0, 60.0, 85.0])
    table = coverage(Wavy(), 9e6, 50.0, elevation_deg=elevation, mode=mode, **TX)
    np.testing.assert_array_equal(table["elevation_deg"], elevation)
    assert table.meta["mode"] == mode
    for k, ray in enumerate(trace(Wavy(), 9e6, elevation, 50.0, mode=Mode(mode), **TX)):
        assert table["status"][k] == ray.status
        if not ray.landed:
            assert np.isnan(table["beside_km"][k])
            continue
        # a right triangle on the sphere: along the circle, then at right angles to it
        away = float(geo.distance_km(40.0, -80.0, ray.lat_deg[-1], ray.lon_deg[-1])) / RE_KM
        bearing = float(geo.azimuth_deg(40.0, -80.0, ray.lat_deg[-1], ray.lon_deg[-1])) - 50.0
        beside = np.arcsin(np.sin(away) * np.sin(np.radians(bearing)))
        along = np.arctan2(np.sin(away) * np.cos(np.radians(bearing)), np.cos(away))
        assert table["beside_km"][k] == pytest.approx(RE_KM * beside, abs=1e-3)
        assert table["ground_distance_km"][k] == pytest.approx(RE_KM * along, abs=1e-3)
        assert table["group_path_km"][k] == pytest.approx(ray.group_path_km[-1], abs=1e-3)


def test_coverage_without_a_mode_has_the_columns_it_had():
    assert "beside_km" not in coverage(layer((0, 2e-5, -4e-5)), 9e6, 50.0, elevation_deg=[30.0], **TX).columns


def test_the_two_searches_of_an_ionogram_agree():
    each = [oblique_ionogram(layer((0, 2e-5, -4e-5)), [12e6], mode="X", tracer=t, **PATH) for t in ("plane", "3d")]
    low = [t["elevation_deg"][list(t["branch"]).index("low")] for t in each]
    assert low[0] == pytest.approx(low[1], abs=2e-3)


def test_no_x_wave_above_the_gyrofrequency_is_an_answer():
    assert np.isnan(muf(layer((0, 2e-5, -4e-5), ne_m3=1e8), mode="X", **PATH).freq_hz)


def test_rays_that_cannot_be_aimed_are_reported(monkeypatch):
    monkeypatch.setattr(Plane, "beside_km", lambda self, ray: 1.0)
    with pytest.warns(AccuracyWarning, match="could not be aimed at the receiver"):
        table = oblique_ionogram(layer((0, 2e-5, -4e-5)), [9e6], mode="O", **PATH)
    assert len(table["freq_hz"]) == 0


def test_aiming_gives_up_and_keeps_the_last_try():
    calls = []

    class Stuck:
        """It lands 10 km to the side whatever the azimuth."""

        landed, group_path_km = True, np.array([1000.0])
        lat_deg, lon_deg = np.array([np.degrees(10.0 / RE_KM)]), np.array([5.0])

    def trace(freq_hz, elevation_deg, azimuth_deg):
        calls.append(azimuth_deg)
        return [Stuck() for _ in freq_hz]

    rays = Aim(0.01, 3, 20.0, None).shoot(trace, np.array([1e7]), np.array([30.0]), (0.0, 0.0, 90.0))
    assert len(rays) == 1
    assert len(calls) == 4


@pytest.mark.parametrize("mode", ["O", "X"])
def test_absorption_is_that_along_the_rays_of_the_wave(mode):
    medium = replace(layer((0, 2e-5, -4e-5)), nu_hz=1e3)
    table = oblique_ionogram(medium, [9e6], mode=mode, absorption=mode, **PATH)
    assert table["freq_hz"].size > 0
    for el, az, loss in zip(table["elevation_deg"], table["azimuth_deg"], table["absorption_db"], strict=True):
        ray = trace_one(medium, 9e6, el, az, mode=Mode(mode), **TX)
        assert loss == pytest.approx(absorption_along_ray(medium, ray).total_db, rel=1e-6)


def follow(medium, freq_hz, mode, elevation_deg, azimuth_deg, hops):
    """Where a ray lands after some hops, and its group path: each hop on its own, thrown back like light from a level mirror."""
    place, group, rays = TX, 0.0, []
    for wave in [mode] * hops if isinstance(mode, str) else mode:
        rays.append(trace_one(medium, freq_hz, elevation_deg, azimuth_deg, mode=Mode(wave), **place))
        east, north, up = rays[-1].direction[-1]
        elevation_deg, azimuth_deg = float(np.degrees(np.arcsin(-up))), float(np.degrees(np.arctan2(east, north)))
        place = {"tx_lat_deg": float(rays[-1].lat_deg[-1]), "tx_lon_deg": float(rays[-1].lon_deg[-1])}
        group += rays[-1].group_path_km[-1]
    return place, group, rays


@pytest.mark.parametrize("mode", [pytest.param("O", marks=pytest.mark.slow), "X"])
def test_hops_under_an_upright_field_are_copies_of_one(mode):
    """All is the same at every place and in every direction then, so each of n hops covers a part 1/n of the distance."""
    medium = replace(layer((0, 0, -5e-5)), nu_hz=1e3)
    many = oblique_ionogram(medium, 9e6, hops=(1, 2, 3), mode=mode, absorption=mode, **TX, **to(1200.0, 50.0))
    assert set(many["hops"]) == {1, 2, 3}
    for n in (2, 3):
        several, one = many.where(hops=n), oblique_ionogram(medium, 9e6, mode=mode, absorption=mode, **TX, **to(1200.0 / n, 50.0))
        assert list(several["branch"]) == list(one["branch"])
        np.testing.assert_allclose(several["elevation_deg"], one["elevation_deg"], atol=1e-3)
        np.testing.assert_allclose(several["azimuth_deg"], 50.0, atol=1e-5)
        np.testing.assert_allclose(several["group_path_km"], n * one["group_path_km"], atol=0.05)
        np.testing.assert_allclose(several["absorption_db"], n * one["absorption_db"], rtol=1e-3)


def test_two_x_hops_across_the_field_have_the_range_of_the_quadrature():
    ends = EQUATOR | {"rx_lon_deg": 2 * EQUATOR["rx_lon_deg"]}
    table = oblique_ionogram(layer((0.0, NORTHWARD_T, 0.0)), 13e6, mode="X", hops=2, **ends)
    assert list(table["branch"]) == ["low", "high"]
    for elevation in table["elevation_deg"]:
        assert 2 * across_field_range_km(13e6, elevation) == pytest.approx(2000.0, abs=0.05)


@pytest.mark.parametrize("mode", ["O", pytest.param("X", marks=pytest.mark.slow)])
def test_rays_of_two_hops_under_a_wave_followed_one_by_one(mode):
    """The high ray goes up 4 degrees flatter than that of one hop over half of the distance, which is lost on its second hop."""
    path = TX | to(2000.0, 50.0)
    medium = Wavy()
    table = oblique_ionogram(medium, 13e6, mode=mode, hops=2, **path)
    assert list(table["branch"]) == ["low", "high"]
    for el, az, group in zip(table["elevation_deg"], table["azimuth_deg"], table["group_path_km"], strict=True):
        end, expected, _ = follow(medium, 13e6, mode, el, az, 2)
        assert geo.distance_km(end["tx_lat_deg"], end["tx_lon_deg"], path["rx_lat_deg"], path["rx_lon_deg"]) < 0.05
        assert group == pytest.approx(expected, abs=0.05)
    high = oblique_ionogram(medium, 13e6, mode=mode, **TX, **to(1000.0, 50.0)).where(branch="high")
    assert high["elevation_deg"][0] > table["elevation_deg"][1] + 3.0


@pytest.mark.parametrize(
    ("mode", "hops"), [("O", 2), *(pytest.param(m, n, marks=pytest.mark.slow) for m, n in (("X", 2), ("O", 3)))]
)
def test_several_hops_take_as_long_on_the_way_back(mode, hops):
    path = TX | to(2000.0, 50.0)
    back = {a + c: path[b + c] for a, b in (("tx", "rx"), ("rx", "tx")) for c in ("_lat_deg", "_lon_deg")}
    freqs = [9e6, 13e6] if hops == 2 else [9e6]
    there, again = (oblique_ionogram(Wavy(), freqs, mode=mode, hops=hops, **p) for p in (path, back))
    assert len(there) == (3 if hops == 2 else 1)
    np.testing.assert_allclose(np.sort(there["group_path_km"]), np.sort(again["group_path_km"]), atol=0.05)


def test_layers_and_absorption_of_hops_that_differ():
    """Sporadic E over the first half of the path only: it carries the first hop there, and the F layer the second."""
    patch = {"thickness_km": 0.5, "length_km": 250.0, "width_km": 250.0}
    es = SporadicELayer(*(float(v) for v in geo.destination(40.0, -80.0, 50.0, 200.0)), foEs_hz=4e6, **patch)
    medium = PerturbedMedium(replace(layer((1e-5, 2e-5, -4.4e-5)), nu_hz=1e3), [es])
    ends = to(1300.0, 50.0)
    table = oblique_ionogram(medium, 8e6, mode="O", hops=2, absorption="O", **TX, **ends)
    mixed = table.where(layer="Es+F")
    assert len(mixed) == 1
    end, group, rays = follow(medium, 8e6, "O", mixed["elevation_deg"][0], mixed["azimuth_deg"][0], 2)
    assert [r.meta["apex_km"] > 150 for r in rays] == [False, True]
    assert geo.distance_km(end["tx_lat_deg"], end["tx_lon_deg"], ends["rx_lat_deg"], ends["rx_lon_deg"]) < 0.1
    assert mixed["group_path_km"][0] == pytest.approx(group, abs=0.1)
    assert mixed["absorption_db"][0] == pytest.approx(sum(absorption_along_ray(medium, r).total_db for r in rays), rel=1e-3)


def test_every_way_to_be_o_or_x_on_two_hops_across_the_field():
    """The ranges of the two hops are those of the quadrature for the wave of each, and add up to the distance."""
    ends = EQUATOR | {"rx_lon_deg": 2 * EQUATOR["rx_lon_deg"]}
    medium = layer((0.0, NORTHWARD_T, 0.0))
    table = oblique_ionogram(medium, 13e6, mode="both", hops=2, ground="sea", **ends)
    assert list(dict.fromkeys(table["waves"])) == ["O+O", "O+X", "X+O", "X+X"]
    ranges = {"O": partial(across_field_range_km, field_t=0.0), "X": across_field_range_km}
    for waves, elevation, loss in zip(table["waves"], table["elevation_deg"], table["ground_loss_db"], strict=True):
        assert sum(ranges[w](13e6, elevation) for w in waves.split("+")) == pytest.approx(2000.0, abs=0.05)
        assert (loss < 2.0) == (waves in {"O+O", "X+X"})  # sea takes some of a wave with a level magnetic field


@pytest.mark.parametrize("waves", ["O+X", pytest.param("X+O", marks=pytest.mark.slow)])
def test_mixed_paths_under_a_wave_followed_one_by_one(waves):
    path, medium = TX | to(2000.0, 50.0), Wavy()
    table = oblique_ionogram(medium, 9e6, mode="both", hops=2, **path).where(waves=waves)
    assert len(table) == 1
    row = {name: table[name][0] for name in table.columns}
    end, group, rays = follow(medium, 9e6, waves.split("+"), row["elevation_deg"], row["azimuth_deg"], 2)
    assert geo.distance_km(end["tx_lat_deg"], end["tx_lon_deg"], path["rx_lat_deg"], path["rx_lon_deg"]) < 0.05
    assert row["group_path_km"] == pytest.approx(group, abs=0.05)
    assert row["ground_loss_db"] == pytest.approx(ground_loss_db(medium, rays, "wet"), abs=0.01)


def test_both_waves_of_one_hop_with_their_absorption():
    medium = replace(layer((0, 2e-5, -4e-5)), nu_hz=1e3)
    both = oblique_ionogram(medium, [9e6], mode="both", absorption="both", **PATH)
    for mode in "OX":
        alone, mine = oblique_ionogram(medium, [9e6], mode=mode, absorption=mode, **PATH), both.where(waves=mode)
        assert len(mine) == len(alone)
        for name in ("elevation_deg", "group_path_km", "absorption_db"):
            np.testing.assert_allclose(mine[name], alone[name], rtol=1e-9)
        assert (mine["ground_loss_db"] == 0).all()
    assert "waves" not in oblique_ionogram(medium, [9e6], **PATH).columns


def test_landings_beyond_half_of_the_way_round_the_earth():
    """The distance goes on growing there and does not change its sign."""
    plane = Plane(layer((0, 0, -5e-5)), 0.0, 0.0, 90.0, 0.0, default_parameters(), mode=Mode.O, later=(Mode.O,) * 7)
    fan = plane.shoot(9e6, np.array([3.0, 8.0]))
    for ray, distance in zip(fan.ray, fan.distance_km, strict=True):
        hops = hops_of(ray)
        assert len(hops) == 8
        # on the equator the longitudes add up
        turned = sum((h.lon_deg[-1] - h.lon_deg[0]) % 360.0 for h in hops)
        assert distance == pytest.approx(RE_KM * np.radians(turned), abs=1e-3)
    assert fan.distance_km[0] > np.pi * RE_KM > fan.distance_km[1]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"hops": 2, "tracer": "3d"}, "one hop only"),
        ({"absorption": "O"}, "absorption of that wave only"),
        ({"freqs_hz": [1e6]}, "above the gyrofrequency"),
        ({"medium": layer()}, "need the magnetic field"),
    ],
)
def test_refusals(options, message):
    given = {"medium": layer((0, 2e-5, -4e-5)), "freqs_hz": [9e6], "mode": "X"} | PATH | options
    with pytest.raises(InputError, match=message):
        oblique_ionogram(**given)


def test_a_muf_without_a_field_is_refused():
    with pytest.raises(InputError, match="need the magnetic field"):
        muf(layer(), mode="X", **PATH)


@pytest.mark.parametrize("sound", [skip_distance, coverage])
def test_landing_without_a_field_or_below_the_gyrofrequency_is_refused(sound):
    with pytest.raises(InputError, match="need the magnetic field"):
        sound(layer(), 9e6, 50.0, mode="X", **TX)
    with pytest.raises(InputError, match="above the gyrofrequency"):
        sound(layer((0, 2e-5, -4e-5)), 1e6, 50.0, mode="X", **TX)
