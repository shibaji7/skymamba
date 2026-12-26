# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Beside a grid nothing is known: soundings refuse such places, and say when rays leave the grid on their way."""

import warnings

import numpy as np
import pytest

from skymamba.errors import AccuracyWarning, GridError
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.ionosphere.medium import GridMedium
from skymamba.sounding import (
    blanketing_frequency_hz,
    coverage,
    muf,
    muf_estimate,
    oblique_ionogram,
    skip_distance,
    vertical_ionogram,
)
from skymamba.sounding._common import warn_once
from skymamba.sounding._layers import layers_of, peaks_above

from .cases import FAST, TX

ALT = np.arange(80.0, 600.0, 10.0)


def grid(west=-100.0, east=-60.0):
    """A layer without gradients between 30 and 50 degrees north, from 0 to 3600 s."""
    ne = np.broadcast_to(ChapmanLayer().profile(ALT)[0], (2, 4, 5, ALT.size))
    return GridMedium(np.linspace(30, 50, 4), np.linspace(west, east, 5), ALT, ne, time_s=[0.0, 3600.0])


INSIDE = {"rx_lat_deg": 41.0, "rx_lon_deg": -70.0}
OUTSIDE = {"rx_lat_deg": 41.0, "rx_lon_deg": -55.0}


def along(tool, **where):
    if tool is oblique_ionogram:
        return tool(grid(), 8e6, params=FAST, **where)
    return tool(grid(), params=FAST, **where)


@pytest.mark.parametrize("tool", [oblique_ionogram, muf, muf_estimate])
def test_a_path_with_an_end_outside_is_refused(tool):
    with pytest.raises(GridError, match="receiver"):
        along(tool, **TX, **OUTSIDE)
    with pytest.raises(GridError, match="transmitter"):
        along(tool, tx_lat_deg=40.0, tx_lon_deg=-101.0, **INSIDE)
    with pytest.raises(GridError, match="7200"):
        along(tool, **TX, **INSIDE, time_s=7200.0)


def test_a_path_that_bulges_out_of_the_grid_has_no_estimate():
    ends = {"tx_lat_deg": 49.9, "tx_lon_deg": -99.0, "rx_lat_deg": 49.9, "rx_lon_deg": -61.0}
    with pytest.raises(GridError, match="middle of the path"):
        muf_estimate(grid(), **ends)


@pytest.mark.parametrize("place", [{"lat_deg": 40.0, "lon_deg": -20.0}, {"lat_deg": 40.0, "lon_deg": -80.0, "time_s": 7200.0}])
def test_a_site_outside_is_refused(place):
    with pytest.raises(GridError, match="site"):
        vertical_ionogram(grid(), [5e6], modes=["isotropic"], **place)
    with pytest.raises(GridError, match="site"):
        blanketing_frequency_hz(grid(), mode="isotropic", **place)


def test_no_layers_are_named_where_nothing_is_known():
    with pytest.raises(GridError, match="outside the medium"):
        peaks_above(grid(), 40.0, -20.0, 0.0, FAST, step_km=1.0)
    with pytest.raises(GridError, match="outside the medium"):
        layers_of(grid(), np.array([40.0]), np.array([-20.0]), np.array([200.0]), 0.0, FAST)
    assert [p.layer for p in peaks_above(grid(), 40.0, -80.0, 0.0, FAST, step_km=1.0)] == [
        "F"
    ]  # above its top there is nothing either


def test_rays_that_leave_the_grid_are_reported():
    where = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
    with pytest.warns(AccuracyWarning, match="left the medium through a side"):
        table = oblique_ionogram(grid(east=-69.0), 12e6, **where, **INSIDE, params=FAST)
    assert len(table) >= 1  # the receiver is inside, and some rays land there
    with pytest.warns(AccuracyWarning, match="left the medium through a side"):
        muf(grid(east=-69.0), **where, **INSIDE, params=FAST)
    with pytest.warns(AccuracyWarning, match="left the medium through a side"):
        skip_distance(grid(east=-79.0), 12e6, 90.0, **where, params=FAST)
    with pytest.raises(GridError, match="transmitter"):
        coverage(grid(east=-81.0), 12e6, 90.0, **where)


def test_no_warning_in_a_grid_that_is_wide_enough():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = oblique_ionogram(grid(-180.0, 0.0), 8e6, **TX, **INSIDE, params=FAST)
    assert len(table) == 1


def test_warnings_of_one_kind_come_once_and_do_not_hide_others():
    with pytest.warns(AccuracyWarning) as seen, warn_once():
        for n in range(3):
            warnings.warn(f"{n + 1} of 9 rays left, {1.5e-3 * n:g} km", AccuracyWarning, stacklevel=1)
        warnings.warn("a ray is pushed 7.5e+02 km sideways", AccuracyWarning, stacklevel=1)
    text = [str(w.message) for w in seen]
    assert text == ["1 of 9 rays left, 0 km (first of 3 such warnings)", "a ray is pushed 7.5e+02 km sideways"]
