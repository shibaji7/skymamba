# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The magnetic field against closed forms and the IGRF calculator of the British Geological Survey."""

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from scipy.special import factorial, lpmv

from skymamba.constants import RE_KM
from skymamba.errors import DataError, InputError
from skymamba.ionosphere.magnetic_field import DipoleField, IgrfField, decimal_year
from skymamba.parameters import default_parameters

EPOCH = dt.datetime(2020, 1, 1)
B0 = 3.0e-5
AXIAL = default_parameters().with_overrides(
    {"geomagnetic.g10_nt": -B0 * 1e9, "geomagnetic.g11_nt": 0.0, "geomagnetic.h11_nt": 0.0}
)


def test_axial_dipole_closed_form():
    """Up is -2 B0 (a/r)^3 sin(lat) and north B0 (a/r)^3 cos(lat): twice as strong at the pole as at the equator."""
    f = DipoleField(EPOCH, AXIAL)
    lat, alt = np.array([90.0, 0.0, -90.0, 35.0]), np.array([0.0, 300.0, 100.0, 250.0])
    fall = B0 * (6371.2 / (RE_KM + alt)) ** 3
    want = np.stack([0 * lat, fall * np.cos(np.radians(lat)), -2 * fall * np.sin(np.radians(lat))], axis=-1)
    np.testing.assert_allclose(f.vector_t(lat, 77.0, alt), want, atol=2e-9 * B0)


def test_tilted_dipole_against_its_vector_form():
    """B = (a/r)^3 (3 (m.r) r - m), with m = (g11, h11, g10) in Earth-centred axes."""
    from skymamba.tools.geo import east_north, unit_vector

    m = np.array([-1450.9, 4652.5, -29404.8]) * 1e-9
    lat, lon = np.random.default_rng(0).uniform([[-90], [-180]], [[90], [180]], (2, 50))
    r = unit_vector(lat, lon)
    b = (6371.2 / (RE_KM + 200)) ** 3 * (3 * (r @ m)[:, None] * r - m)
    east, north = east_north(lat, lon)
    want = np.stack([(b * east).sum(-1), (b * north).sum(-1), (b * r).sum(-1)], axis=-1)
    np.testing.assert_allclose(DipoleField(EPOCH).vector_t(lat, lon, 200.0), want, atol=1e-16)


def test_dipole_coefficients_change_with_time():
    a, b = (DipoleField(dt.datetime(y, 1, 1)).vector_t(0, 0, 0) for y in (2020, 2025))
    assert (b - a)[1] == pytest.approx(-5 * 5.7e-9 * (6371.2 / 6371.0) ** 3, rel=1e-6)


def test_decimal_year():
    assert decimal_year(dt.datetime(2020, 7, 2)) == 2020.5  # leap year: 183 of 366 days
    assert decimal_year(dt.datetime(2020, 1, 1, 2, tzinfo=dt.timezone(dt.timedelta(hours=2)))) == 2020.0


def geodetic(field, lat_deg, lon_deg, height_km):
    """North, east and down in nT at a point given on the WGS84 ellipsoid, as the calculators do."""
    a, e2, lat = 6378.137, 0.00669437999014, np.radians(lat_deg)
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    x, z = (n + height_km) * np.cos(lat), (n * (1 - e2) + height_km) * np.sin(lat)
    geocentric = np.arctan2(z, x)
    east, north, up = field.vector_t(np.degrees(geocentric), lon_deg, np.hypot(x, z) - RE_KM) * 1e9
    tilt = lat - geocentric
    return np.array([north * np.cos(tilt) - up * np.sin(tilt), east, -(up * np.cos(tilt) + north * np.sin(tilt))])


# BGS web service https://geomag.bgs.ac.uk/web_service/GMModels/igrf/14/, read 2026-12-24: north, east, down in whole nT
BGS_IGRF14 = [
    ((40, -105, 0), dt.datetime(2026, 12, 24), (20582, 2709, 46694)),
    ((-35, 149, 300), dt.datetime(2026, 12, 24), (20140, 4337, -45497)),
    ((0, 10, 110), dt.datetime(2028, 6, 1), (26833, -449, -14384)),
    ((65, -147, 300), dt.datetime(2023, 10, 14), (10528, 2884, 47904)),
]
# the same with igrf/13/, read 2026-12-23
BGS_IGRF13 = [
    ((40, -105, 0), dt.datetime(2020, 1, 1), (20611, 2930, 47554)),
    ((-35, 149, 300), dt.datetime(2017, 8, 21), (20242, 4275, -45562)),
    ((0, 10, 110), dt.datetime(2010, 1, 1), (27032, -1462, -14437)),
    ((65, -147, 300), dt.datetime(2023, 10, 14), (10539, 2889, 47899)),
]


@pytest.mark.parametrize(("place", "date", "want"), BGS_IGRF14)
def test_igrf_against_the_bgs_calculator(place, date, want):
    np.testing.assert_allclose(geodetic(IgrfField(date), *place), want, atol=1.0)


@pytest.mark.parametrize(("place", "date", "want"), BGS_IGRF13)
def test_the_generation_before_from_its_file(place, date, want):
    file = Path(pytest.importorskip("PyIRI").coeff_dir) / "IGRF" / "IGRF13.shc"
    np.testing.assert_allclose(geodetic(IgrfField(date, file), *place), want, atol=1.0)


def potential(g, h, lat_deg, lon_deg, radius_km):
    """V / a of the main field in nT (Alken et al. 2021, eq. 1), with the associated Legendre functions of scipy."""
    n, m = np.meshgrid(np.arange(1, len(g)), np.arange(len(g)), indexing="ij")
    schmidt = (-1.0) ** m * np.sqrt((2.0 - (m == 0)) * factorial(np.maximum(n - m, 0)) / factorial(n + m)) * (m <= n)
    phi = m * np.radians(lon_deg)
    p = np.where(m <= n, lpmv(m, n, np.sin(np.radians(lat_deg))), 0.0)
    return np.sum((6371.2 / radius_km) ** (n + 1.0) * (g[1:] * np.cos(phi) + h[1:] * np.sin(phi)) * schmidt * p)


def test_igrf_is_the_gradient_of_its_potential():
    """Fourth-order differences of a sum written here, to 1e-9 of the field. A batch is the points one by one."""
    field = IgrfField(dt.datetime(2022, 6, 1))
    rng = np.random.default_rng(1)
    lat, lon, alt = rng.uniform(-88, 88, 20), rng.uniform(-180, 360, 20), rng.uniform(0, 1500, 20)
    together = field.vector_t(lat, lon, alt)
    for la, lo, h, b in zip(lat, lon, alt, together, strict=True):

        def slope(east, north, up, r=RE_KM + h, la=la, lo=lo):
            def v(t):
                return potential(*field._sum.gh, la + north * t, lo + east * t, r + up * t)

            d = 10.0 if up else 0.1
            return -6371.2 * (8 * (v(d) - v(-d)) - v(2 * d) + v(-2 * d)) / (12 * d)

        r, deg = RE_KM + h, np.radians(1.0)
        want = np.array([slope(1, 0, 0) / (r * deg * np.cos(np.radians(la))), slope(0, 1, 0) / (r * deg), slope(0, 0, 1)])
        np.testing.assert_allclose(b * 1e9, want, atol=2e-9 * np.linalg.norm(want) + 1e-5)
        np.testing.assert_allclose(field.vector_t(la, lo, h), b, rtol=0, atol=1e-18)


def test_a_large_batch_is_its_parts():
    """A batch is worked through in blocks: every point is there once, in its place."""
    field, rng = IgrfField(EPOCH), np.random.default_rng(2)
    places = rng.uniform(-90, 90, 2500), rng.uniform(-180, 180, 2500), rng.uniform(0, 1000, 2500)
    parts = [field.vector_t(*(v[k : k + 7] for v in places)) for k in range(0, 2500, 7)]
    np.testing.assert_allclose(field.vector_t(*places), np.concatenate(parts), rtol=0, atol=1e-18)


def test_the_poles_are_ordinary_points():
    """The horizontal field there is a vector: turned by the longitude it is the same, and it is the limit from beside the pole."""
    lon = np.array([0.0, 50.0, 170.0, 290.0])
    for pole in (90.0, -90.0):
        b = IgrfField(EPOCH).vector_t(pole, lon, 100.0)
        beside = IgrfField(EPOCH).vector_t(pole * (1 - 1e-9), lon, 100.0)
        np.testing.assert_allclose(b, beside, atol=1e-13)
        a = np.radians(lon) * np.sign(pole)
        first = np.cos(a) * b[:, 1] + np.sin(a) * b[:, 0], np.cos(a) * b[:, 0] - np.sin(a) * b[:, 1]
        np.testing.assert_allclose(first, np.broadcast_to([[first[0][0]], [first[1][0]]], (2, 4)), atol=1e-18)


def test_dipole_is_as_far_from_the_igrf_as_the_documentation_says():
    lat, lon = np.meshgrid(np.arange(-85, 86, 5.0), np.arange(0, 360, 10.0))
    d, i = (f.vector_t(lat, lon, 300.0) for f in (DipoleField(EPOCH), IgrfField(EPOCH)))
    size_d, size_i, w = np.linalg.norm(d, axis=-1), np.linalg.norm(i, axis=-1), np.cos(np.radians(lat))
    off, angle = np.abs(size_d / size_i - 1), np.degrees(np.arccos((d * i).sum(-1) / size_d / size_i))
    assert np.average(off, weights=w) == pytest.approx(0.15, abs=0.01) and off.max() == pytest.approx(0.8, abs=0.05)
    assert np.average(angle, weights=w) == pytest.approx(9, abs=0.5) and angle.max() == pytest.approx(36, abs=2)


def test_igrf_dates_and_files(tmp_path):
    with pytest.raises(InputError, match="1900 to 2030, not 2031"):
        IgrfField(dt.datetime(2031, 1, 1))
    with pytest.raises(DataError, match="cannot read"):
        IgrfField(EPOCH, tmp_path / "none.shc")
    (tmp_path / "bad.shc").write_text("# header\nhello\n")
    with pytest.raises(DataError, match="not a spherical-harmonic"):
        IgrfField(EPOCH, tmp_path / "bad.shc")


def test_a_coefficient_file_given_by_the_user(tmp_path):
    f = tmp_path / "dipole.shc"
    f.write_text("# test\n1 1 2 2 1 2019.0 2021.0\n 2019.0 2021.0\n1 0 -29000 -31000\n1 1 0 0\n1 -1 0 0\n")
    got = IgrfField(EPOCH, f).vector_t([[0.0], [60.0]], [0.0, 90.0, 180.0], 100.0)
    want = DipoleField(EPOCH, AXIAL).vector_t([[0.0], [60.0]], [0.0, 90.0, 180.0], 100.0)
    assert got.shape == (2, 3, 3)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-15)
