# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Oblique ionograms against closed forms, another tracer and each other."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from skymamba.absorption import absorption_along_ray
from skymamba.errors import AccuracyWarning, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium, UniformMedium
from skymamba.ionosphere.medium import ProfileMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace.multihop import multihop
from skymamba.raytrace.ray2d import trace_plane
from skymamba.raytrace.ray3d import trace
from skymamba.sounding import Layer, oblique_ionogram
from skymamba.sounding._fan import Fan, Search, land_at
from skymamba.sounding.oblique import _UNITS, _Corrections
from skymamba.tools import geo

from . import quasi_parabolic as qp
from .cases import FAST, TX, NorthwardGradient, QuasiParabolic, to, with_es

Q = QuasiParabolic()


def test_rays_of_a_quasi_parabolic_layer():
    t = oblique_ionogram(Q, [6e6, 10e6, 14e6], **TX, **to(1000.0), hops=(1, 2), params=FAST)
    found = [(f / 1e6, int(n), b) for f, n, b in zip(t["freq_hz"], t["hops"], t["branch"], strict=True)]
    one = [(6, 1, "low"), (6, 2, "low"), (10, 1, "low"), (10, 2, "low"), (10, 2, "high"), (14, 1, "low"), (14, 1, "high")]
    assert found == one  # below the critical frequency, 9 MHz, there is no high ray; two hops of 500 km end at 10.4 MHz
    for f, n, el, group in zip(t["freq_hz"], t["hops"], t["elevation_deg"], t["group_path_km"], strict=True):
        distance, exact = qp.hop(f, el, *Q.shape)
        assert n * distance == pytest.approx(1000.0, abs=0.02 * n)
        assert group == pytest.approx(n * exact, abs=2e-3)
    np.testing.assert_allclose(t["delay_ms"], t["group_path_km"] / 299.792458)
    np.testing.assert_allclose(
        t["free_space_loss_db"], 32.4478 + 20 * np.log10(t["freq_hz"] / 1e6 * t["group_path_km"]), atol=1e-3
    )
    assert (np.abs(t["miss_km"]) <= 0.01 * t["hops"]).all() and np.isnan(t["absorption_db"]).all()
    assert set(t["layer"]) == {"F"} and t["azimuth_deg"] == pytest.approx(60.0)


@pytest.mark.parametrize("medium", [with_es(foEs_hz=4e6), PerturbedMedium(Q, [])])
def test_frequencies_do_not_influence_each_other(medium):
    """The searches share their calls of the tracer. The table is that of one frequency at a time."""
    f = np.array([5e6, 9e6, 12e6, 15e6, 30e6])
    tables = [
        oblique_ionogram(
            medium, f, **TX, **to(900.0), hops=(1, 2), params=FAST.with_overrides({"sounding.frequencies_at_once": n})
        )
        for n in (1, 3, 8)
    ]
    assert len(tables[0]) >= 6
    for t in tables[1:]:
        for name in _UNITS:
            if t[name].dtype.kind == "f":
                np.testing.assert_allclose(t[name], tables[0][name], rtol=0, atol=1e-7, err_msg=name)
            else:
                assert t[name].tolist() == tables[0][name].tolist()


Z = np.arange(60.0, 900.0, 2.0)
E_AND_F = ProfileMedium(
    Z,
    ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0).profile(Z)[0]
    + ChapmanLayer(peak_ne_m3=2e11, peak_km=110.0, scale_km=8.0).profile(Z)[0],
)


@pytest.mark.parametrize("part", [0.98, 0.95])  # below, the high ray needs a finer angle than sounding.finest_step_deg
def test_each_ray_is_listed_once(part):
    """Next to penetration the landing errors of neighbouring rays are rounding noise, and change sign many times at one ray."""
    ends = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0, "rx_lat_deg": 0.0, "rx_lon_deg": np.degrees(3500.0 / 6371.0)}
    t = oblique_ionogram(E_AND_F, [part * 21.843952305522308e6], **ends)
    assert t["branch"].tolist() == ["low", "high"]
    assert np.diff(t["elevation_deg"]).min() > 2.5e-4 and (np.abs(t["miss_km"]) <= 0.01).all()


def fan_of(elevation_deg, miss_km):
    el = np.array(elevation_deg, dtype=float)
    layer = np.full(el.size, Layer.F, dtype=object)
    return Fan(el, 1000.0 + np.array(miss_km, dtype=float), layer, np.full(el.size, None, dtype=object))


@pytest.mark.parametrize(
    ("elevation_deg", "miss_km", "expected"),
    [
        ([10, 10 + 1e-6, 10 + 2e-6, 10 + 3e-6, 11], [-50, 2e-3, -1e-3, 3e-3, 60], ["high"]),  # noise at one high ray
        ([10, 10.5, 10.5 + 1e-6, 10.5 + 2e-6, 11], [50, 2e-3, -3e-3, 1e-3, 60], ["low", "high"]),  # both, about to merge
        ([10, 10.4, 10.5, 10.6, 11], [50, 5e-3, -1e-3, 5e-3, 60], ["low"]),  # one ray stands for both
        ([10, 10.1, 12, 12.1], [50, -5e-3, 4e-3, 60], ["low", "high"]),
        ([10, 10.1, 11, 12, 12.1], [50, -5e-3, -30, 4e-3, 60], ["low", "high"]),  # two rays
    ],
)
def test_noise_does_not_multiply_rays(elevation_deg, miss_km, expected):
    search = land_at(fan_of(elevation_deg, miss_km), 1000.0, replace(Search.read(FAST), max_rounds=0))
    with pytest.raises(StopIteration) as end:
        next(search)
    found = end.value.value[0]
    assert ["low" if f.slope_km_deg < 0 else "high" for f in found] == expected
    assert all(abs(f.miss_km) <= 0.01 for f in found)


def test_low_and_high_ray_merge_at_the_muf():
    best = qp.muf_hz(1000.0, *Q.shape)
    t = oblique_ionogram(Q, best * np.array([1 - 1e-3, 1 - 1e-5, 1 + 1e-5]), **TX, **to(1000.0), params=FAST)
    wide, narrow = np.diff(t["elevation_deg"])[[0, 2]]
    assert t["branch"].tolist() == ["low", "high", "low", "high"] and (t["freq_hz"] < best).all()
    assert wide / narrow == pytest.approx(10.0, rel=0.05)  # they meet as the square root of the distance to the MUF


def test_a_frequency_that_goes_through_sporadic_e():
    t = oblique_ionogram(with_es(foEs_hz=4e6), [9.5e6], **TX, **to(400.0), params=FAST)
    assert t["layer"].tolist() == ["F", "F"]  # foEs sec(i) is 8.6 MHz


def test_sporadic_e_is_a_mirror_at_its_height():
    t = oblique_ionogram(with_es(foEs_hz=4e6), [8e6], **TX, **to(400.0), params=FAST)
    assert t["layer"].tolist() == ["Es", "F"]
    es = t.where(layer="Es", branch="low")
    assert es["apex_km"][0] == pytest.approx(105.0, abs=0.6)
    # a mirror at the height of reflection: the straight path up and down again
    half, r = 200.0 / 6371.0, 6371.0 + es["apex_km"][0]
    mirror = 2 * np.sqrt(6371.0**2 + r**2 - 2 * 6371.0 * r * np.cos(half))
    assert es["group_path_km"][0] == pytest.approx(mirror, abs=1.0)


def test_absorption_is_that_along_the_ray():
    medium = ChapmanLayer(nu_hz=1e4)
    t = oblique_ionogram(medium, 12e6, **TX, **to(1000.0), hops=(1, 2), absorption="isotropic", params=FAST)
    for n, el, loss in zip(t["hops"], t["elevation_deg"], t["absorption_db"], strict=True):
        ray = trace_plane(medium, 12e6, el, 60.0, **TX)[0]
        assert loss == pytest.approx(n * absorption_along_ray(medium, ray).total_db, rel=1e-5)


def test_hops_over_a_medium_that_is_not_known_to_be_layered():
    alike = PerturbedMedium(Q, [])
    a, b = (oblique_ionogram(m, 10e6, **TX, **to(1000.0), hops=2, params=FAST) for m in (Q, alike))
    assert len(a) == len(b) == 2
    np.testing.assert_allclose(a["group_path_km"], b["group_path_km"], atol=0.1)
    np.testing.assert_allclose(a["elevation_deg"], b["elevation_deg"], atol=1e-3)


@pytest.mark.slow
def test_two_hops_under_a_tilted_layer_followed_by_the_other_tracer():
    medium = NorthwardGradient(Q, 0.02)
    t = oblique_ionogram(medium, 10e6, **TX, **to(900.0, 0.0), hops=2, params=FAST)
    assert len(t) == 2
    for el, group in zip(t["elevation_deg"], t["group_path_km"], strict=True):
        one = trace(medium, 10e6, el, 0.0, **TX)[0]
        lat, up = float(one.lat_deg[-1]), -one.direction[-1, 2]
        two = trace(medium, 10e6, float(np.degrees(np.arcsin(up))), 0.0, tx_lat_deg=lat, tx_lon_deg=-80.0)[0]
        end = geo.distance_km(40.0, -80.0, two.lat_deg[-1], two.lon_deg[-1])
        assert end == pytest.approx(900.0, abs=0.15)  # sounding.hop_tol_km is 0.1
        assert one.group_path_km[-1] + two.group_path_km[-1] == pytest.approx(group, abs=0.15)
        assert abs(lat - 40.0 - np.degrees(450.0 / 6371.0)) > 0.02  # the two hops are not alike


@pytest.mark.parametrize("start_deg", [40.0, 49.5])
def test_corrections_find_a_high_ray_next_to_penetration(start_deg):
    # the distance grows as the logarithm of what is left to penetration at 50 deg, and is reached 3e-3 deg before it
    def miss(el):
        return -100.0 * np.log(50.0 - el) - 580.0

    search = _Corrections(start_deg, 100.0 / (50.0 - start_deg), 2.5e-4)
    for _ in range(20):
        el = search.elevation_deg
        if el >= 50.0:
            assert search.lost()
        elif abs(miss(el)) < 0.1:
            break
        else:
            search.landed(miss(el))
    assert abs(miss(el)) < 0.1 and 50.0 - el == pytest.approx(np.exp(-5.8), rel=1e-3)


def test_corrections_give_up_next_to_penetration():
    search = _Corrections(49.9999, 1.0, 2.5e-4)
    assert not search.lost()  # nothing has landed yet
    search.landed(-1e-4)
    assert search.elevation_deg == pytest.approx(50.0) and not search.lost()


def test_three_dimensions_give_the_same_rays():
    wide = FAST.with_overrides(
        {
            "ray3d.max_step_km": 100.0,
            "ray3d.max_height_step_km": 20.0,
            "homing.plane_step_deg": 0.5,
            "homing.elevation_step_deg": 5.0,
        }
    )
    flat, space = (oblique_ionogram(Q, 14e6, **TX, **to(1000.0), tracer=t, params=wide) for t in ("plane", "3d"))
    assert flat["branch"].tolist() == space["branch"].tolist() == ["low", "high"]
    for name in ("elevation_deg", "azimuth_deg", "group_path_km", "apex_km"):
        np.testing.assert_allclose(flat[name], space[name], atol=0.02)


def test_no_ray_is_an_empty_table():
    t = oblique_ionogram(UniformMedium(), [5e6, 10e6], **TX, **to(1000.0), hops=(1, 2), params=FAST)
    assert len(t) == 0 and list(t.columns) == list(_UNITS) and t["hops"].dtype == np.int64
    assert len(oblique_ionogram(Q, 28e6, **TX, **to(1000.0), params=FAST)) == 0
    assert len(oblique_ionogram(Q, [], **TX, **to(1000.0))) == 0


def test_hops_that_do_not_connect_are_reported():
    # the critical frequency is 7.6 MHz above the middle of the first hop and 5.4 MHz above that of the second, which goes through
    medium = NorthwardGradient(Q, -0.15)
    with pytest.warns(AccuracyWarning, match="candidates of several hops"):
        t = oblique_ionogram(medium, 8e6, **TX, **to(1000.0, 0.0), hops=2, params=FAST)
    assert len(t) == 0


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"hops": 0}, "hops"),
        ({"hops": ()}, "hops"),
        ({"tracer": "2d"}, "tracer"),
        ({"tracer": "3d", "hops": 2}, "one hop"),
        ({"freqs_hz": [-1.0]}, "freq_hz"),
    ],
)
def test_bad_arguments(bad, message):
    arguments = {"freqs_hz": [1e7]} | bad
    with pytest.raises(InputError, match=message):
        oblique_ionogram(Q, **arguments, **TX, **to(1000.0))


def test_a_jump_past_the_receiver_is_counted_and_not_searched_for_ever():
    """A search is given rays whose distance jumps at 20 degrees: it stops there and says so, and still finds the ray at 30 degrees."""
    search = Search.read(FAST)

    def rays(el):
        miss = np.where(el < 20.0, -400.0, 300.0) - np.where(el > 25.0, 60.0 * (el - 25.0), 0.0)
        return Fan(el, 1000.0 + miss, np.full(el.size, Layer.F, dtype=object), np.full(el.size, None, dtype=object))

    looking, traced = land_at(rays(np.arange(10.0, 40.0)), 1000.0, search), 0
    with pytest.raises(StopIteration) as end:
        wanted = next(looking)
        while True:
            traced += wanted.size
            wanted = looking.send(rays(wanted))
    assert [f.elevation_deg for f in end.value.value.found] == pytest.approx([30.0], abs=1e-3)
    assert end.value.value.left == 1 and traced < 200


@pytest.mark.slow
def test_a_wave_over_a_tilted_layer_is_sounded_and_says_what_is_missing():
    """This took more than 15 minutes; the rows are those of single rays, and a branch that is left out is counted."""
    wave = TravellingWave(lat_deg=40.0, lon_deg=-105.0, amplitude=0.15, wavelength_km=300.0, period_s=1500.0, azimuth_deg=30.0)
    layer = SporadicELayer(40.0, -105.0, foEs_hz=4e6, tilt_deg=0.3)
    medium = PerturbedMedium(ChapmanLayer(peak_ne_m3=8e11, peak_km=290.0, scale_km=45.0), [wave, layer])
    ends = {"tx_lat_deg": 40.0, "tx_lon_deg": -105.0, "rx_lat_deg": 44.0, "rx_lon_deg": -96.0}
    with pytest.warns(AccuracyWarning) as seen:
        t = oblique_ionogram(medium, [5e6, 8e6, 11e6], **ends, hops=[1, 2])
    assert {1, 2} <= set(t["hops"].tolist()) and (np.abs(t["miss_km"]) <= 0.1).all()
    assert any("branches of rays are left out" in str(w.message) for w in seen)
    goal = float(geo.distance_km(40.0, -105.0, 44.0, -96.0))
    for f, n, el, az in zip(t["freq_hz"], t["hops"], t["elevation_deg"], t["azimuth_deg"], strict=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AccuracyWarning)
            rays = multihop(trace_plane, medium, f, el, az, tx_lat_deg=40.0, tx_lon_deg=-105.0, max_hops=int(n))
        end = float(rays[-1].lat_deg[-1]), float(rays[-1].lon_deg[-1])
        assert float(geo.distance_km(40.0, -105.0, *end)) == pytest.approx(goal, abs=0.11)
