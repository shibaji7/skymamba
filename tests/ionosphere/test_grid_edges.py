# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Beside a grid, and before or after its times, nothing is known: no solver may take it for free space."""

import numpy as np
import pytest

from skymamba.absorption import absorption_along_ray, absorption_map, highest_affected_frequency, vertical_absorption
from skymamba.absorption.uncertainty import ScaledMedium
from skymamba.contracts import Mode, RayStatus
from skymamba.errors import GridError, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.medium import GridMedium, ProfileMedium, SliceMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace import magnetoionic, ray2d, ray3d
from skymamba.raytrace.doppler import doppler_shift_hz
from skymamba.raytrace.homing import follow, home
from skymamba.raytrace.multihop import multihop
from skymamba.raytrace.vertical import ionogram, layer_peaks, reflection_height_km, virtual_height_km
from skymamba.scintillation.plane import VerticalPlane
from skymamba.sounding import skip_distance

F_LAYER = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
ALT = np.arange(80.0, 601.0, 10.0)
LAT, LON = np.linspace(20, 50, 4), np.linspace(-100, -60, 5)
HOUR = 3600.0
PLACE = {"lat_deg": 40.0, "lon_deg": -80.0, "time_s": 0.0}
OUTSIDE = {
    "west": {"lon_deg": -120.0},
    "south": {"lat_deg": 10.0},
    "before": {"time_s": -60.0},
    "after": {"time_s": 2 * HOUR},
}
outside = pytest.mark.parametrize("change", OUTSIDE.values(), ids=OUTSIDE)
HEIGHTS = np.array([0.0, 50.0, 69.0, 70.0, 75.0, 79.99, 80.0, 300.0, 600.0])
TO_THE_WEST = {"tx_lat_deg": 40.0, "tx_lon_deg": -99.0}


def grid(lat=LAT, lon=LON, times=(0.0, HOUR), **kw):
    front = () if times is None else (len(times),)
    ne = np.broadcast_to(F_LAYER.profile(ALT)[0], (*front, len(lat), len(lon), ALT.size))
    kw = {"nu_hz": 1e3, "b_enu_t": (0.0, 2e-5, -4e-5)} | kw
    return GridMedium(lat, lon, ALT, ne, time_s=times, **kw)


GRID = grid()


def tx(place):
    return {f"tx_{k}" if k != "time_s" else k: v for k, v in place.items()}


@outside
@pytest.mark.parametrize(
    "medium",
    [
        GRID,
        PerturbedMedium(GRID, [SporadicELayer(lat_deg=40.0, lon_deg=-80.0, foEs_hz=5e6)]),
        PerturbedMedium(GRID, [TravellingWave(0.2, 300.0, 1200.0, 40.0, -80.0)]),
        ScaledMedium(GRID, 2.0, 0.5),
    ],
    ids=["grid", "sporadic E", "wave", "scaled"],
)
def test_nothing_is_known_there_at_any_height(medium, change):
    s = medium.state(**(PLACE | change), alt_km=HEIGHTS)
    for a in (s.ne_m3, s.grad_ne_m3_km, s.dne_dt_m3_s, s.nu_hz, s.b_t):
        assert np.isnan(a).all()
    here = medium.state(**PLACE, alt_km=HEIGHTS)
    assert np.isfinite(here.ne_m3).all() and (here.ne_m3[:4] < 1e-30).all()  # the layer has a faint tail


def test_beyond_the_ends_of_a_slice():
    s = SliceMedium(0, 0, 90, [0.0, 1000.0], ALT, np.stack([F_LAYER.profile(ALT)[0]] * 2))
    ne = s.state(0.0, np.degrees(np.array([[-1.0], [0.0], [1000.0], [1001.0]]) / 6371.0), HEIGHTS).ne_m3
    np.testing.assert_array_equal(np.isnan(ne).all(axis=1), [True, False, False, True])
    assert np.isfinite(ne[1:3]).all()
    ray = ray2d.trace_plane(s, 5e6, [30.0], 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)[0]  # from the very edge
    assert ray.status is RayStatus.GROUND


def test_a_place_on_the_edge_is_inside_whatever_its_rounding():
    lat, lon = np.array([20.1, 50.1]), np.array([-100.1, -60.1])
    g = grid(lat.astype(np.float32).astype(float), lon.astype(np.float32).astype(float), [0.0, 0.1 * HOUR])
    corners = np.meshgrid(lat, lon + np.array([[0.0], [360.0]]))
    for time_s in (0.0, 0.1 * HOUR, 360.0 + 1e-9, -1e-9):
        for change in (0.0, 1e-12, -1e-12):
            assert np.isfinite(g.state(corners[0] + change, corners[1] - change, 300.0, time_s).ne_m3).all()
    assert np.isnan(g.state(20.1 - 1e-4, -80.0, 0.0).ne_m3) and np.isnan(g.state(30.0, -60.1 + 1e-4, 0.0).ne_m3)
    (ray,) = ray3d.trace(g, 6e6, 30.0, 45.0, tx_lat_deg=20.1, tx_lon_deg=-100.1)
    assert ray.status is RayStatus.GROUND


@pytest.mark.parametrize("lon", [np.arange(0, 360, 10.0), np.arange(-180, 181, 10.0), np.arange(-175, 180, 10.0)])
def test_a_grid_round_the_earth_has_no_side(lon):
    g = grid(np.linspace(-90, 90, 19), lon, None)
    s = g.state(np.array([-90.0, 0, 90])[:, None], np.linspace(-360, 720, 217), np.array([0.0, 75, 300])[:, None, None])
    assert np.isfinite(s.ne_m3).all() and (s.ne_m3[0] == 0).all()


def test_one_time_holds_for_all_times():
    for m in (grid(times=None), ProfileMedium(ALT, F_LAYER.profile(ALT)[0])):
        assert ionogram(m, [5e6], modes=["isotropic"], **(PLACE | {"time_s": 1e9})).status[0, 0] is RayStatus.REFLECTED


# --- solvers ---


@pytest.mark.parametrize("place", [{"lon_deg": -20.0}, {"time_s": 7200.0}], ids=["beside the grid", "after its last time"])
def test_ionogram_outside_a_grid_is_not_called_penetration(place):
    """Found by an independent search: PENETRATED came back, as if the layer above were too thin to reflect."""
    assert ionogram(GRID, [5e6], modes=[Mode.ISOTROPIC], **(PLACE | place)).status[0, 0] is RayStatus.LEFT_GRID


@outside
def test_vertical_sounding_has_no_answer_there(change):
    where = PLACE | change
    gram = ionogram(GRID, [5e6, 30e6], **where)
    assert (gram.status == RayStatus.LEFT_GRID).all() and np.isnan(gram.virtual_height_km).all()
    assert np.isnan(reflection_height_km(GRID, 5e6, **where)) and np.isnan(virtual_height_km(GRID, 5e6, **where))
    assert not layer_peaks(GRID, **where).critical_hz.size
    es = PerturbedMedium(GRID, [SporadicELayer(lat_deg=where["lat_deg"], lon_deg=where["lon_deg"], foEs_hz=8e6)])
    assert ionogram(es, [5e6], modes=["isotropic"], **where).status[0, 0] is RayStatus.LEFT_GRID


@outside
def test_no_ray_starts_there(change):
    where = tx(PLACE | change)
    with pytest.raises(GridError, match=r"transmitter .* at time_s = .* is outside the medium"):
        ray2d.trace_plane(GRID, 10e6, [20.0], 90.0, **where)
    for tracer in (ray3d.trace, lambda *a, **k: magnetoionic.trace(*a, mode=Mode.X, **k)):
        with pytest.raises(GridError, match=r"transmitter .* at time_s = .* is outside the medium"):
            tracer(GRID, 10e6, 20.0, 90.0, **where)
    with pytest.raises(GridError, match="outside the medium"):
        skip_distance(GRID, 10e6, 90.0, **where)


@pytest.mark.parametrize("elevation", [2.0, 85.0])
def test_a_ray_that_flies_out_under_the_layer_has_left_the_grid(elevation):
    """With 2 degrees it passes the side 85 km away at a height of 3.6 km; with 85 degrees it is reflected and lands inside."""
    (low,) = ray2d.trace_plane(GRID, 5e6, [elevation], 270.0, **TO_THE_WEST)
    (same,) = ray3d.trace(GRID, 5e6, elevation, 270.0, **TO_THE_WEST)
    (o,) = magnetoionic.trace(GRID, 5e6, elevation, 270.0, mode=Mode.O, **TO_THE_WEST)
    want = RayStatus.LEFT_GRID if elevation < 45 else RayStatus.GROUND
    for ray in (low, same, o):
        assert ray.status is want
        if want is RayStatus.LEFT_GRID:
            assert ray.lon_deg[-1] == pytest.approx(-100.0, abs=5e-5) and ray.alt_km[-1] == pytest.approx(3.6, abs=0.3)


def test_a_ray_does_not_come_back_from_outside():
    """A long hop that would land beside the grid: it ends where it leaves the side, and the next hop is not tried."""
    hops = multihop(ray2d.trace_plane, GRID, 10e6, 10.0, 90.0, tx_lat_deg=30.0, tx_lon_deg=-80.0, max_hops=5)
    assert hops[-1].status is RayStatus.LEFT_GRID and len(hops) < 5
    assert hops[-1].lon_deg[-1] == pytest.approx(-60.0, abs=5e-5)


def test_homing_refuses_a_receiver_that_no_ray_can_reach():
    path = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0, "rx_lat_deg": 40.0}
    with pytest.raises(GridError, match=r"receiver .* is outside the medium"):
        home(GRID, 8e6, **path, rx_lon_deg=-55.0)
    with pytest.raises(GridError, match="outside the medium"):
        home(GRID, 8e6, **path, rx_lon_deg=-72.0, time_s=2 * HOUR)
    with pytest.raises(GridError, match="outside the medium"):
        follow(GRID, 8e6, [0.0, 2 * HOUR], **path, rx_lon_deg=-72.0)


@outside
def test_absorption_is_not_known_there(change):
    where = PLACE | change
    for top in (None, 100.0, 60.0):
        a = vertical_absorption(GRID, [5e6], mode=Mode.O, top_km=top, **where)
        assert np.isnan(a.total_db).all() and np.isnan(a.reflection_km).all()
    lats, lons = [where["lat_deg"]], [where["lon_deg"]]
    m = absorption_map(GRID, 5e6, lats, lons, mode=Mode.ISOTROPIC, top_km=60.0, time_s=where["time_s"])
    assert np.isnan(m.total_db).all()
    f = highest_affected_frequency(GRID, lats, lons, mode=Mode.ISOTROPIC, top_km=100.0, time_s=where["time_s"])
    assert np.isnan(f).all()


def test_a_ray_given_to_another_time():
    (ray,) = ray3d.trace(GRID, 8e6, 40.0, 90.0, tx_lat_deg=40.0, tx_lon_deg=-80.0)
    assert ray.status is RayStatus.GROUND
    with pytest.raises(InputError, match="starts outside the medium"):
        absorption_along_ray(GRID, ray, time_s=2 * HOUR)
    with pytest.raises(GridError, match="not known"):
        doppler_shift_hz(GRID, ray, time_s=2 * HOUR)


@pytest.mark.parametrize("change", [{"lon_deg": -120.0}, {"lon_deg": -59.95}, {"time_s": 2 * HOUR}])
def test_cuts_through_a_medium_refuse_it(change):
    """Also with a part of the cut inside, and below the lowest level."""
    where = PLACE | change
    time_s = where.pop("time_s")
    plane = VerticalPlane(**where, azimuth_deg=90.0, width_km=20.0, bottom_km=40.0, top_km=60.0, dx_km=0.5, dz_km=5.0)
    with pytest.raises(InputError):
        plane.sample(GRID, time_s)
