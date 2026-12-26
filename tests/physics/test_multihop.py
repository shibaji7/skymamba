# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Several hops: symmetry in a layered medium, sums on the sphere, and fresh traces from the landing points."""

import itertools

import numpy as np
import pytest

from skymamba.contracts import RayStatus
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, UniformMedium
from skymamba.raytrace.multihop import multihop
from skymamba.raytrace.ray2d import trace_plane

from .test_ray2d import RE_KM, TX, Tilted, ground_range_km, unit


def hops(medium=None, elevation_deg=15.0, max_hops=3, trace_fn=trace_plane, **options):
    return multihop(trace_fn, medium or ChapmanLayer(), 10e6, elevation_deg, 60.0, max_hops=max_hops, **TX, **options)


def test_hops_in_a_layered_medium_are_equal():
    out = hops()
    assert [h.meta["hop"] for h in out] == [1, 2, 3]
    assert all(h.landed for h in out)
    for name in ("group_path_km", "phase_path_km", "ray_length_km"):
        ends = [getattr(h, name)[-1] for h in out]
        np.testing.assert_allclose(np.diff([0.0, *ends]), ends[0], rtol=0, atol=1e-5)
        assert all(getattr(b, name)[0] == getattr(a, name)[-1] for a, b in itertools.pairwise(out))
    assert [h.meta["elevation_deg"] for h in out] == pytest.approx([15.0] * 3, abs=1e-6)


def test_ranges_add_up_on_one_great_circle():
    out = hops()
    single = ground_range_km(out[0])
    assert ground_range_km(out[-1]) == pytest.approx(3 * single, abs=1e-4)
    pole = np.cross(unit(40.0, -80.0), unit(out[0].lat_deg[-1], out[0].lon_deg[-1]))
    pole /= np.linalg.norm(pole)
    for h in out:
        assert np.abs(unit(h.lat_deg, h.lon_deg) @ pole).max() * RE_KM < 1e-6


def test_second_hop_is_a_fresh_trace_in_the_medium_there():
    medium = Tilted(slope=0.6, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0)
    first, second = hops(medium, max_hops=2)
    e, n, u = first.direction[-1]
    start = {"tx_lat_deg": first.lat_deg[-1], "tx_lon_deg": first.lon_deg[-1]}
    fresh = trace_plane(medium, 10e6, np.degrees(np.arcsin(-u)), np.degrees(np.arctan2(e, n)), **start)[0]
    np.testing.assert_allclose(second.lat_deg, fresh.lat_deg, rtol=0, atol=1e-8)
    np.testing.assert_allclose(second.group_path_km - first.group_path_km[-1], fresh.group_path_km, rtol=0, atol=1e-6)
    assert abs((second.group_path_km[-1] - first.group_path_km[-1]) - first.group_path_km[-1]) > 10.0


def test_stops_when_a_hop_does_not_land():
    out = hops(UniformMedium(), max_hops=5)
    assert len(out) == 1
    assert out[0].status is RayStatus.PENETRATED
    # the layer gets thinner along the path until the ray goes through
    thinning = Tilted(slope=-1.0, lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0)
    out = hops(thinning, elevation_deg=25.0, max_hops=9)
    assert 1 < len(out) < 9
    assert all(h.landed for h in out[:-1])
    assert not out[-1].landed


def test_vertical_ray_keeps_its_plane():
    out = multihop(trace_plane, ChapmanLayer(), 6e6, 90.0, 60.0, max_hops=3, **TX)
    assert [h.meta["azimuth_deg"] for h in out] == [60.0] * 3
    assert out[-1].lat_deg[-1] == pytest.approx(40.0, abs=1e-10)


def test_transmitter_height_holds_for_the_first_hop():
    first, second = hops(max_hops=2, tx_alt_km=20.0)
    assert first.alt_km[0] == 20.0
    assert abs(second.alt_km[0]) < 1e-9


def test_any_tracer_and_bad_input():
    single = hops(trace_fn=lambda *a, **k: trace_plane(*a, **k)[0], max_hops=2)
    assert len(single) == 2
    with pytest.raises(InputError, match="one ray"):
        hops(elevation_deg=[10.0, 20.0])
    for bad in (0, -1, 2.5, 2.0, True, "2"):
        with pytest.raises(InputError, match="max_hops"):
            hops(max_hops=bad)
    assert len(hops(max_hops=np.int64(2))) == 2


def test_longitudes_stay_within_180_degrees():
    """Eastwards over the date line in several hops."""
    out = multihop(trace_plane, ChapmanLayer(), 10e6, 10.0, 90.0, tx_lat_deg=0.0, tx_lon_deg=170.0, max_hops=3)
    lon = np.concatenate([h.lon_deg for h in out])
    assert np.abs(lon).max() <= 180.0
    assert lon[-1] < 0
