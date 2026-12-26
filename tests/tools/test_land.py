# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Land and sea against the geography of the Earth."""

import numpy as np
import pytest

from skymamba.tools import geo, land

PLACES = {
    "Kansas": (38.9, -99.4, True),
    "Greenland": (72.0, -40.0, True),
    "South Pole": (-90.0, 0.0, True),
    "Antarctica at the date line": (-86.0, 180.0, True),
    "Ross Ice Shelf": (-81.0, 180.0, False),
    "Chukotka, beyond the date line": (67.0, -175.0, True),
    "Isle Royale, in Lake Superior": (48.0, -88.9, True),
    "Lake Superior": (47.7, -87.5, False),
    "Caspian Sea": (42.0, 50.5, False),
    "North Pole": (90.0, 0.0, False),
    "Gulf of Guinea": (0.0, 0.0, False),
    "Pacific at the date line": (0.0, 180.0, False),
    "Hudson Bay": (60.0, -85.0, False),
}


@pytest.mark.parametrize("name", PLACES)
def test_known_places(name):
    lat, lon, expected = PLACES[name]
    assert bool(land.is_land(lat, lon)) is expected
    assert bool(land.is_land(lat, lon + 360.0)) is expected


def test_the_part_of_the_earth_that_is_land():
    """148.9 million km^2 of land out of 510.1 (CIA World Factbook), less about 0.5 % for the lakes left out."""
    n = 200_000
    k = np.arange(n) + 0.5  # points spread evenly over a sphere: a Fibonacci lattice
    lat, lon = np.degrees(np.arcsin(1.0 - 2.0 * k / n)), np.degrees(np.pi * (1.0 + np.sqrt(5.0)) * k)
    assert land.is_land(lat, lon).mean() == pytest.approx(148.9 / 510.1, abs=0.01)


def test_coastlines_part_land_from_sea():
    """A step of 25 km to each side of a long coast finds land on one side and sea on the other."""
    lat, lon = max(land.coastlines(), key=lambda line: line[0].size)
    assert (lat[0], lon[0]) == (lat[-1], lon[-1])
    along = geo.azimuth_deg(lat[:-1], lon[:-1], lat[1:], lon[1:])
    sides = [land.is_land(*geo.destination(lat[:-1], lon[:-1], along + turn, 5.0)) for turn in (-90.0, 90.0)]
    assert (sides[0] != sides[1]).mean() > 0.75  # not everywhere: capes and islets are narrower
    assert max(s.mean() for s in sides) > 0.85  # land is always on the same side of the outline


def test_shapes():
    assert land.is_land([[10.0], [20.0]], [0.0, 5.0, 10.0]).shape == (2, 3)
    assert land.is_land(10.0, 5.0).shape == ()
