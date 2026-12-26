# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Small files with the layout of the real ones, made here from a known density."""

import numpy as np
import pytest

from skymamba.tools.geo import unit_vector

LAT, LON = np.array([-90.0, -30, 30, 90]), np.arange(0.0, 360, 60)
KB = 1.380649e-23


def density(lat, lon, alt):
    """Electron density in m^-3, different along every axis."""
    return (
        1e12 * np.exp(-(((alt - 300) / 80) ** 2)) * (1 + 0.3 * np.sin(np.radians(lat))) * (1 + 0.2 * np.cos(np.radians(lon - 30)))
    )


def on_grid(lat, lon, alt):
    return density(*np.meshgrid(lat, lon, alt, indexing="ij"))


def write(path, dims, variables, attributes=None):
    netcdf = pytest.importorskip("netCDF4")
    with netcdf.Dataset(path, "w") as d:
        for name, n in dims.items():
            d.createDimension(name, n)
        for name, (axes, values, unit) in variables.items():
            v = d.createVariable(name, np.asarray(values).dtype, axes)
            v[...] = values
            if unit:
                v.units = unit
        d.setncatts(attributes or {})
    return path


def to_magnetic(pole_lat, pole_lon):
    """Matrix from Earth-centred axes to axes with z along the magnetic pole."""
    z = unit_vector(pole_lat, pole_lon)
    y = np.cross([0, 0, 1.0], z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z])


def gemini_points(kind, pole=(79.0, 289.0), n=(9, 8, 41)):
    """Latitude, longitude, height (km), magnetic colatitude and longitude of a grid ``(x3, x2, x1)`` in GEMINI's order."""
    n3, n2, n1 = n
    if kind == "cartesian":
        theta, phi, alt = np.meshgrid(
            np.radians(np.linspace(26, 22, n3)), np.radians(np.linspace(260, 266, n2)), np.linspace(80, 500, n1), indexing="ij"
        )
    else:
        phi, shell = np.radians(np.linspace(330, 336, n3)), np.linspace(1.6, 2.0, n2)
        r_low, r_high = (6370 + 70) / 6370, (6370 + 600) / 6370
        s = np.linspace(0, 1, n1)
        r = r_low + s * (r_high - r_low)  # every line from 70 to 600 km in the north
        theta = np.arcsin(np.sqrt(r[None, :] / shell[:, None]))
        theta, r = (np.broadcast_to(a, (n3, n2, n1)) for a in (theta, r))
        phi, alt = np.broadcast_to(phi[:, None, None], (n3, n2, n1)), r * 6370 - 6370
    v = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1) @ to_magnetic(*pole)
    lat, lon = np.degrees(np.arcsin(v[..., 2])), np.mod(np.degrees(np.arctan2(v[..., 1], v[..., 0])), 360)
    return lat, lon, alt, theta, phi
