# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Geometry on the sphere, against facts that need no program."""

import numpy as np
import pytest

from skymamba.constants import RE_KM
from skymamba.raytrace import _geometry as g

QUARTER = 0.5 * np.pi * RE_KM


@pytest.mark.parametrize(
    ("a", "b", "range_km", "bearing"),
    [
        ((0, 0), (0, 90), QUARTER, 90),
        ((0, 0), (0, -90), QUARTER, 270),
        ((0, 10), (90, 0), QUARTER, 0),
        ((45, 20), (44, 20), RE_KM * np.radians(1), 180),
        ((-30, 179.5), (-30, 179.5), 0, 0),
        # equal latitudes 60 deg, 180 deg of longitude apart: over the pole
        ((60, 0), (60, 180), RE_KM * np.radians(60), 0),
    ],
)
def test_range_and_bearing(a, b, range_km, bearing):
    d, az = g.great_circle(*a, *b)
    assert d == pytest.approx(range_km, abs=1e-8)
    assert (az - bearing + 180) % 360 - 180 == pytest.approx(0, abs=1e-8)


def test_short_ranges_keep_their_digits():
    d, _ = g.great_circle(50, 10, 50 + np.degrees(1e-6 / RE_KM), 10)
    assert d == pytest.approx(1e-6, rel=1e-5)


def test_positions_round_trip_everywhere():
    rng = np.random.default_rng(1)
    lat, lon, alt = rng.uniform(-90, 90, 500), rng.uniform(0, 360, 500), rng.uniform(0, 900, 500)
    la, lo, al = g.to_spherical(g.to_cartesian(lat, lon, alt), near_lon_deg=180.0)
    np.testing.assert_allclose(la, lat, atol=1e-10)
    np.testing.assert_allclose(lo, lon, atol=1e-9)
    np.testing.assert_allclose(al, alt, atol=1e-9)


def test_longitude_stays_near_the_reference():
    p = g.to_cartesian(10.0, np.array([179.0, 181.0]), 0.0)
    np.testing.assert_allclose(g.to_spherical(p, 179.0)[1], [179, 181])
    np.testing.assert_allclose(g.to_spherical(p, -179.0)[1], [-181, -179])


def test_the_basis_is_right_handed_and_vectors_round_trip():
    lat, lon = np.array([-90.0, -20.0, 0.0, 65.0, 90.0]), np.array([0.0, 200.0, 45.0, -100.0, 30.0])
    e, n, u = g.enu_basis(lat, lon)
    np.testing.assert_allclose(np.cross(e, n), u, atol=1e-15)
    v = np.random.default_rng(2).normal(size=(5, 3))
    np.testing.assert_allclose(g.cartesian_to_enu(g.enu_to_cartesian(v, (e, n, u)), (e, n, u)), v, atol=1e-14)


def test_directions():
    np.testing.assert_allclose(g.direction_enu([0, 0, 90], [0, 90, 0]), [[0, 1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    el, az = g.elevation_azimuth_deg(g.direction_enu(np.array([10.0, 80.0]), np.array([350.0, 181.0])))
    np.testing.assert_allclose(el, [10, 80])
    np.testing.assert_allclose(az, [350, 181])


def test_destination_undoes_great_circle():
    for lat0, lon0 in ((0.0, 0.0), (52.0, 179.0), (-89.0, 10.0), (90.0, 0.0)):
        distance, bearing = np.meshgrid([1.0, 900.0, 15000.0], [0.5, 90.0, 200.0, 359.0])
        lat, lon = g.destination(lat0, lon0, distance, bearing)
        back = g.great_circle(lat0, lon0, lat, lon)
        np.testing.assert_allclose(back[0], distance, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(back[1], bearing, atol=1e-9)
        assert np.abs(lon - lon0).max() <= 180.0
