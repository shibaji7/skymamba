# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays followed in time against full searches, and how they begin and end."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pytest

from skymamba.contracts import MediumState, Mode
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace.homing import follow, home

LAYER = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, b_enu_t=(0.0, 2e-5, -4e-5))
PLACES = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0, "rx_lat_deg": 45.0, "rx_lon_deg": -72.0}
WAVE = TravellingWave(
    amplitude=0.1, wavelength_km=300.0, period_s=1800.0, lat_deg=42.5, lon_deg=-76.0, azimuth_deg=135.0, tilt_deg=30.0
)


@dataclass(frozen=True)
class Fading:
    """A Chapman layer whose density changes as exp(rate (t - start))."""

    layer: ChapmanLayer = LAYER
    rate_s: float = -1e-3
    start_s: float = 0.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m, f = self.layer.state(lat_deg, lon_deg, alt_km), np.exp(self.rate_s * (time_s - self.start_s))
        return MediumState(f * m.ne_m3, f * m.grad_ne_m3_km, self.rate_s * f * m.ne_m3, b_t=m.b_t)

    def thin_layers(self):
        return self.layer.thin_layers()


@pytest.mark.parametrize("mode", [Mode.ISOTROPIC, Mode.O, pytest.param(Mode.X, marks=pytest.mark.slow)])
def test_the_followed_ray_is_the_one_a_search_finds(mode):
    medium, fan = PerturbedMedium(LAYER, [WAVE]), {"min_elevation_deg": 24.0, "max_elevation_deg": 32.0}
    rough = follow(medium, 10e6, [0.0, 150.0], mode=mode, search_every=0, **PLACES, **fan)[0].rays
    assert max(r.miss_km for r in rough) < 1e-3  # far below the tolerance of 0.01 km
    fan["tol_km"] = 1e-5
    times = [0.0, 150.0, 300.0]
    (ray,) = follow(medium, 10e6, times, mode=mode, search_every=0, **PLACES, **fan)
    np.testing.assert_array_equal(ray.times_s, times)
    assert ray.ended_s is None
    assert [r.ray.meta["time_s"] for r in ray.rays] == times
    (again,) = home(medium, 10e6, time_s=300.0, mode=mode, **PLACES, **fan)
    assert ray.rays[-1].miss_km < 1e-5
    assert ray.rays[-1].elevation_deg == pytest.approx(again.elevation_deg, abs=1e-3)
    assert ray.rays[-1].azimuth_deg == pytest.approx(again.azimuth_deg, abs=1e-3)
    assert ray.rays[-1].ray.phase_path_km[-1] == pytest.approx(again.ray.phase_path_km[-1], abs=1e-4)
    assert abs(ray.rays[0].azimuth_deg - ray.rays[-1].azimuth_deg) > 0.1


@lru_cache
def skip_time(freq_hz):
    """When the skip distance of the fading layer passes the receiver: from the ranges of many rays, without homing."""
    from scipy.optimize import brentq

    from skymamba.raytrace._geometry import great_circle
    from skymamba.raytrace.ray3d import trace

    far = float(great_circle(40.0, -80.0, 45.0, -72.0)[0])

    def spare(t):
        rays = trace(Fading(), freq_hz, np.arange(28.0, 45.0, 0.1), 45.0, tx_lat_deg=40, tx_lon_deg=-80, time_s=t)
        ends = np.array([(r.lat_deg[-1], r.lon_deg[-1]) for r in rays if r.landed])
        return great_circle(40.0, -80.0, ends[:, 0], ends[:, 1])[0].min() - far

    return brentq(spare, 0.0, 600.0, xtol=0.5)


def test_low_and_high_ray_end_together_at_the_skip_distance():
    """Neither jumps to the other: the elevations close in from both sides and never cross."""
    end = skip_time(12e6)
    times = np.arange(end - 90.0, end + 50.0, 20.0)
    found = follow(Fading(), 12e6, times, search_every=0, min_elevation_deg=15.0, max_elevation_deg=60.0, **PLACES)
    assert len(found) == 2
    low, high = ([r.elevation_deg for r in f.rays] for f in found)
    assert np.all(np.diff(low) > 0)
    assert np.all(np.diff(high) < 0)
    assert low[-1] < high[-1]
    for f in found:
        assert f.ended_s is not None
        assert f.ended_s == pytest.approx(end, abs=20.0)
        assert f.times_s[-1] < f.ended_s


def test_new_rays_come_with_a_search_only():
    """The same layer growing: the receiver leaves the skip zone."""
    end = skip_time(12e6)
    growing = Fading(rate_s=1e-3, start_s=2 * end)  # as dense at t = end as the fading layer
    times = end + np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
    options = PLACES | {"min_elevation_deg": 15.0, "max_elevation_deg": 60.0}
    assert follow(growing, 12e6, times, search_every=0, **options) == []
    found = follow(growing, 12e6, times, search_every=4, **options)
    assert len(found) == 2
    assert all(f.times_s.tolist() == [times[4]] and f.ended_s is None for f in found)


def test_refusals():
    for bad in ({"times_s": []}, {"times_s": [[0.0]]}, {"times_s": [np.nan]}, {"times_s": [0.0], "search_every": -1}):
        with pytest.raises(InputError):
            follow(LAYER, 10e6, **bad, **PLACES)
    with pytest.raises(InputError, match="time_s"):
        follow(LAYER, 10e6, [0.0], time_s=3.0, **PLACES)
