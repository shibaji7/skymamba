# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Geometry and differences written separately from the package, to check the structures with."""

import numpy as np
from scipy.spatial.transform import Rotation

RE = 6371.0


def cartesian(lat, lon, r=1.0):
    phi, lam = np.radians(lat), np.radians(lon)
    return np.stack(np.broadcast_arrays(r * np.cos(phi) * np.cos(lam), r * np.cos(phi) * np.sin(lam), r * np.sin(phi)), axis=-1)


def geographic(xyz):
    r = np.linalg.norm(xyz, axis=-1)
    return np.degrees(np.arcsin(xyz[..., 2] / r)), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])), r


def destination(lat, lon, azimuth, angle_rad):
    """Point reached along a great circle (spherical triangle)."""
    p, a, s = np.radians(lat), np.radians(azimuth), np.asarray(angle_rad)
    lat2 = np.arcsin(np.sin(p) * np.cos(s) + np.cos(p) * np.sin(s) * np.cos(a))
    dlon = np.arctan2(np.sin(a) * np.sin(s) * np.cos(p), np.cos(s) - np.sin(p) * np.sin(lat2))
    return np.degrees(lat2), lon + np.degrees(dlon)


def along_track(lat0, lon0, azimuth, lat, lon):
    """Angles (rad) along and to the right of a great circle, from haversine distance and bearing."""
    p0, p, dl = np.radians(lat0), np.radians(lat), np.radians(np.asarray(lon) - lon0)
    d = 2 * np.arcsin(np.sqrt(np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2))
    bearing = np.arctan2(np.sin(dl) * np.cos(p), np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(dl))
    off = bearing - np.radians(azimuth)
    right = np.arcsin(np.sin(d) * np.sin(off))
    return np.arctan2(np.sin(d) * np.cos(off), np.cos(d)), right


def carried(lat, lon, centre_lat, centre_lon, azimuth, angle_rad):
    """Points moved with the rigid rotation that takes the centre ``angle_rad`` along a great circle."""
    a = cartesian(centre_lat, centre_lon)
    b = cartesian(*destination(centre_lat, centre_lon, azimuth, 0.5))
    axis = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
    lat2, lon2, _ = geographic(Rotation.from_rotvec(angle_rad * axis).apply(cartesian(lat, lon)))
    return lat2, lon2


def _difference(f, h):
    """Central difference of order 6."""
    return (45 * (f(h) - f(-h)) - 9 * (f(2 * h) - f(-2 * h)) + (f(3 * h) - f(-3 * h))) / (60 * h)


def numerical_derivatives(value, lat, lon, alt, t, h_km, h_s):
    """Gradient (east, north, up) per km and rate per s of ``value(lat, lon, alt, t)``."""
    r = RE + alt
    east = _difference(lambda d: value(lat, lon + np.degrees(d / (r * np.cos(np.radians(lat)))), alt, t), h_km)
    north = _difference(lambda d: value(lat + np.degrees(d / r), lon, alt, t), h_km)
    up = _difference(lambda d: value(lat, lon, alt + d, t), h_km)
    return np.stack([east, north, up], axis=-1), _difference(lambda d: value(lat, lon, alt, t + d), h_s)


def field_line(apex_km, magnetic_lat_deg, magnetic_lon_deg, equator_lat, lon, declination):
    """Points of ``r = r_apex cos^2`` of magnetic latitude for a centred dipole, in geographic coordinates."""
    m, el = np.radians(magnetic_lat_deg), np.radians(magnetic_lon_deg)
    r = (RE + apex_km) * np.cos(m) ** 2
    local = np.stack(np.broadcast_arrays(r * np.cos(m) * np.cos(el), r * np.cos(m) * np.sin(el), r * np.sin(m)), axis=-1)
    # local: x up at the anchor, y magnetic east, z magnetic north
    turn = Rotation.from_euler("z", lon, degrees=True) * Rotation.from_euler("y", -equator_lat, degrees=True)
    turn = turn * Rotation.from_euler("x", -declination, degrees=True)
    lat2, lon2, r2 = geographic(turn.apply(local.reshape(-1, 3)))
    return lat2, lon2, r2 - RE
