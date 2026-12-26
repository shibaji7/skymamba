# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Great circles against published examples and against known cases."""

import numpy as np
import pytest

from skymamba.constants import RE_KM
from skymamba.errors import InputError
from skymamba.tools import geo

# Ed Williams, Aviation Formulary, "Worked examples": Los Angeles to New York (spherical Earth; angles printed there)
LAX, JFK = (33 + 57 / 60, -(118 + 24 / 60)), (40 + 38 / 60, -(73 + 47 / 60))
NM = np.pi / (180 * 60)  # one nautical mile in radians, as defined there


def test_published_distance_and_course():
    assert geo.distance_km(*LAX, *JFK) / RE_KM == pytest.approx(0.623585, abs=1e-6)
    assert np.radians(geo.azimuth_deg(*LAX, *JFK)) == pytest.approx(1.150035, abs=1e-6)


def test_published_waypoint_and_point_on_the_way():
    lat, lon = geo.destination(*LAX, 66.0, 100 * NM * RE_KM)
    assert (lat, lon) == (pytest.approx(34 + 37 / 60, abs=0.01), pytest.approx(-(116 + 33 / 60), abs=0.01))
    lat, lon, along = geo.path_points(*LAX, *JFK, 6)  # the third point is at 40 %
    assert lat[2] == pytest.approx(38 + 40.167 / 60, abs=1e-4) and lon[2] == pytest.approx(-(101 + 37.570 / 60), abs=1e-4)
    assert along[-1] == pytest.approx(0.623585 * RE_KM, abs=0.01)


def test_quarter_circles_poles_and_antipodes():
    quarter = np.pi / 2 * RE_KM
    assert geo.distance_km(0, 0, [90, -90, 0, 0], [0, 0, 90, 180]) == pytest.approx([quarter, quarter, quarter, 2 * quarter])
    assert geo.azimuth_deg(0, 0, [10, 0, -10, 0], [0, 10, 0, -10]) == pytest.approx([0, 90, 180, 270])
    assert geo.azimuth_deg(90, 0, 0, 30) == pytest.approx(150)  # from the pole everything is south; east is toward 90 E
    lat, lon = geo.destination(90, 0, 150, quarter)
    assert (lat, lon) == (pytest.approx(0, abs=1e-12), pytest.approx(30))
    lat, _ = geo.destination(0, 0, 0, 1.5 * quarter)  # over the pole and down the other side
    assert lat == pytest.approx(45)
    with pytest.raises(InputError, match="antipodes"):
        geo.midpoint(10, 20, -10, -160)


def test_short_distances_keep_their_accuracy():
    step = 1e-8
    assert geo.distance_km(45, 10, 45 + step, 10) == pytest.approx(np.radians(step) * RE_KM, rel=1e-6)


def test_there_and_back_midpoint_and_shapes():
    rng = np.random.default_rng(3)
    lat, lon = rng.uniform(-89, 89, (4, 5)), rng.uniform(-180, 180, (4, 5))
    az, d = rng.uniform(0, 360, 5), rng.uniform(1, 19000, (4, 1))
    lat2, lon2 = geo.destination(lat, lon, az, d)
    assert lat2.shape == (4, 5)
    np.testing.assert_allclose(geo.distance_km(lat, lon, lat2, lon2), np.broadcast_to(d, (4, 5)), rtol=1e-10)
    turn = geo.azimuth_deg(lat, lon, lat2, lon2) - az
    np.testing.assert_allclose(np.sin(np.radians(turn)), 0, atol=1e-9)
    mlat, mlon = geo.midpoint(lat, lon, lat2, lon2)
    np.testing.assert_allclose(geo.distance_km(lat, lon, mlat, mlon), np.broadcast_to(d / 2, (4, 5)), rtol=1e-9)


def test_longitudes_and_bad_path():
    assert geo.wrap_longitude_deg([180, 190, -180, 360, 539]) == pytest.approx([-180, -170, -180, 0, 179])
    with pytest.raises(InputError, match="two points"):
        geo.path_points(0, 0, 1, 1, 1)


def test_local_axes_are_right_handed():
    east, north = geo.east_north([10, -60], [20, 200])
    np.testing.assert_allclose(np.cross(east, north), geo.unit_vector([10, -60], [20, 200]), atol=1e-15)
