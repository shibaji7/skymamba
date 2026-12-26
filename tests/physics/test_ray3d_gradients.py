# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""3D rays in an ionosphere that varies in all directions, against an independent integration in other coordinates."""

import numpy as np
import pytest
from scipy import constants as si
from scipy.integrate import solve_ivp

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, RayStatus
from skymamba.raytrace.ray3d import trace, trace_one

K_HZ2_M3 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)
LAT0, LON0 = 40.0, -100.0


class Waves:
    """Chapman layer times 1 + 0.15 sin(a (lat - lat0)) + 0.1 sin(b (lon - lon0) + 1): wavelengths of about 1100 and 500 km."""

    a, b = 2 * np.pi / 10.0, 2 * np.pi / 6.0  # per degree

    def density(self, lat, lon, alt):
        z = (alt - 300.0) / 50.0
        wave = 1 + 0.15 * np.sin(self.a * (lat - LAT0)) + 0.1 * np.sin(self.b * (lon - LON0) + 1.0)
        return 1e12 * np.exp(0.5 * (1 - z - np.exp(-z))) * wave

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(lat_deg, lon_deg, alt_km)
        z = (alt - 300.0) / 50.0
        layer = 1e12 * np.exp(0.5 * (1 - z - np.exp(-z)))
        ne = np.where(alt > 1000.0, np.nan, self.density(lat, lon, alt))  # the medium ends there
        r, deg = RE_KM + alt, 180 / np.pi
        east = layer * 0.1 * self.b * np.cos(self.b * (lon - LON0) + 1.0) * deg / (r * np.cos(np.radians(lat)))
        north = layer * 0.15 * self.a * np.cos(self.a * (lat - LAT0)) * deg / r
        up = ne * 0.5 * (np.exp(-z) - 1) / 50.0
        return MediumState(ne, np.stack([east, north, up], -1), np.zeros(ne.shape))


def reference(medium, freq_hz, elevation_deg, azimuth_deg):
    """Canonical equations in radius, latitude and longitude; needs the density only (its derivatives by a five-point formula).

    H = (pr^2 + (pa/r)^2 + (po/(r cos a))^2 - 1 + X) / 2.
    """

    def x(q):
        return K_HZ2_M3 * medium.density(np.degrees(q[1]), np.degrees(q[2]), q[0] - RE_KM) / freq_hz**2

    def slope(q, i, h):
        d = np.zeros(3)
        d[i] = h
        return (8 * (x(q + d) - x(q - d)) - (x(q + 2 * d) - x(q - 2 * d))) / (12 * h)

    def rhs(_, y):
        q, (pr, pa, po) = y[:3], y[3:6]
        r, c, s = q[0], np.cos(q[1]), np.sin(q[1])
        return [
            pr,
            pa / r**2,
            po / (r * c) ** 2,
            pa**2 / r**3 + po**2 / (r**3 * c**2) - 0.5 * slope(q, 0, 0.05),
            -(po**2) * s / (r**2 * c**3) - 0.5 * slope(q, 1, 1e-4),
            -0.5 * slope(q, 2, 1e-4),
            1 - x(q),
        ]

    def ground(_, y):
        return y[0] - RE_KM

    ground.terminal, ground.direction = True, -1
    e, a, la = np.radians(elevation_deg), np.radians(azimuth_deg), np.radians(LAT0)
    y0 = [RE_KM, la, np.radians(LON0), np.sin(e), RE_KM * np.cos(e) * np.cos(a), RE_KM * np.cos(la) * np.cos(e) * np.sin(a), 0.0]
    out = solve_ivp(rhs, (0, 6000), y0, method="DOP853", rtol=1e-11, atol=1e-10, max_step=20.0, events=ground)
    end = out.y_events[0][0]
    return np.degrees(end[1]), np.degrees(end[2]), out.t_events[0][0], end[6]


def ground_distance_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return 2 * RE_KM * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


@pytest.mark.parametrize(("freq", "elevation", "azimuth"), [(5e6, 70, 30), (9e6, 45, 130), (12e6, 20, 215), (16e6, 8, 310)])
def test_landing_point_and_paths(freq, elevation, azimuth):
    medium = Waves()
    ray = trace_one(medium, freq, elevation, azimuth, tx_lat_deg=LAT0, tx_lon_deg=LON0)
    lat, lon, group, phase = reference(medium, freq, elevation, azimuth)
    assert ray.status is RayStatus.GROUND
    assert ground_distance_km(ray.lat_deg[-1], ray.lon_deg[-1], lat, lon) < 0.01
    assert ray.group_path_km[-1] == pytest.approx(group, abs=0.01)
    assert ray.phase_path_km[-1] == pytest.approx(phase, abs=0.01)
    # the medium does bend the ray sideways, or this would test nothing new
    p0, a = np.radians(LAT0), np.radians(azimuth)
    c = ground_distance_km(LAT0, LON0, lat, lon) / RE_KM
    in_plane_lat = np.degrees(np.arcsin(np.sin(p0) * np.cos(c) + np.cos(p0) * np.sin(c) * np.cos(a)))
    in_plane_lon = LON0 + np.degrees(
        np.arctan2(np.sin(a) * np.sin(c) * np.cos(p0), np.cos(c) - np.sin(p0) * np.sin(np.radians(in_plane_lat)))
    )
    assert ground_distance_km(lat, lon, in_plane_lat, in_plane_lon) > 1.0


def test_reciprocity():
    medium = Waves()
    for ray in trace(medium, 9e6, [15.0, 30.0, 45.0], [20.0, 140.0, 260.0], tx_lat_deg=LAT0, tx_lon_deg=LON0):
        e, n, u = -ray.direction[-1]
        back = trace_one(
            medium,
            9e6,
            np.degrees(np.arcsin(u)),
            np.degrees(np.arctan2(e, n)),
            tx_lat_deg=ray.lat_deg[-1],
            tx_lon_deg=ray.lon_deg[-1],
        )
        assert ground_distance_km(back.lat_deg[-1], back.lon_deg[-1], LAT0, LON0) < 0.01
        assert back.group_path_km[-1] == pytest.approx(ray.group_path_km[-1], abs=0.01)
        assert back.phase_path_km[-1] == pytest.approx(ray.phase_path_km[-1], abs=0.01)
        np.testing.assert_allclose(back.direction[-1], -ray.direction[0], atol=1e-5)
