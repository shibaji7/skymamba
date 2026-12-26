# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Soundings of the O and X waves through sporadic E, against a quadrature and the search in three dimensions."""

import numpy as np
import pytest
from scipy import constants as si
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from skymamba.constants import RE_KM
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.raytrace.homing import home
from skymamba.raytrace.magnetoionic import trace_one
from skymamba.sounding import Layer, muf, oblique_ionogram
from skymamba.tools import geo

from .cases import SECH2_FWHM, TX, to

X_HZ2 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)
Y_HZ = si.e / (2 * np.pi * si.m_e)
FIELD = (1e-5, 2e-5, -4.4e-5)
ACROSS_T = 4e-5
PATH = TX | to(400.0, 50.0)
SHAPES = {
    "level": {},
    "rippled": {"billow_amplitude_km": 1.0, "billow_wavelength_km": 40.0, "billow_azimuth_deg": 50.0},
    "tilt": {"tilt_deg": 0.5, "tilt_azimuth_deg": 120.0, "length_km": 600.0, "width_km": 600.0},
}


def medium(shape="level"):
    lat, lon = (float(v) for v in geo.destination(40.0, -80.0, 50.0, 200.0))
    es = SporadicELayer(lat, lon, foEs_hz=4e6, thickness_km=0.5, **SHAPES[shape])
    return PerturbedMedium(ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=FIELD), [es])


def across_field_range_km(mode, freq_hz, elevation_deg):
    """Ground range below 105 km of a ray across the field: the index does not depend on the direction, so Bouguer's law holds."""
    y2 = (Y_HZ * ACROSS_T / freq_hz) ** 2 if mode == "X" else 0.0
    level = (RE_KM * np.cos(np.radians(elevation_deg))) ** 2

    def rest(r):
        z, h = (r - RE_KM - 300.0) / 50.0, r - RE_KM
        x = (4e6**2 / np.cosh((h - 105.0) / 0.3) ** 2 + X_HZ2 * 1e12 * np.exp(0.5 * (1 - z - np.exp(-z)))) / freq_hz**2
        return r * r * (1 - x * (1 - x) / (1 - x - y2)) - level if y2 else r * r * (1 - x) - level

    radii = RE_KM + np.arange(95.0, 105.0, 0.01)
    inside = np.array([rest(r) for r in radii]) <= 0
    if not inside.any():
        return 1e5
    k = int(np.argmax(inside))
    top = brentq(rest, radii[k - 1], radii[k], xtol=1e-11)
    # r = top - s^2 takes the singularity at the turning point away
    near = np.sqrt([0.05, 0.3, 1.0, 3.0, 8.0])
    half = quad(
        lambda s: 2 * s / ((top - s * s) * np.sqrt(max(rest(top - s * s), 1e-300))),
        1e-7,
        np.sqrt(top - RE_KM),
        points=near,
        limit=1000,
        epsrel=1e-9,
    )[0]
    return 2 * RE_KM * np.sqrt(level) * half


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["O", "X"])
def test_the_muf_of_sporadic_e_across_the_field_is_that_of_the_quadrature(mode):
    es = SporadicELayer(0.0, 0.0, foEs_hz=4e6, height_km=105.0, thickness_km=0.3 * SECH2_FWHM)
    layers = PerturbedMedium(ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(0.0, ACROSS_T, 0.0)), [es])
    ends = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0, "rx_lat_deg": 0.0, "rx_lon_deg": float(np.degrees(400.0 / RE_KM))}
    found = muf(layers, mode=mode, layer="Es", **ends)

    def beyond(freq_hz):
        near = (found.elevation_deg - 0.4, found.elevation_deg + 0.4)
        ranges = minimize_scalar(
            lambda el: across_field_range_km(mode, freq_hz, el), bounds=near, method="bounded", options={"xatol": 1e-6}
        )
        return ranges.fun - 400.0

    expected = brentq(beyond, 0.999 * found.freq_hz, 1.001 * found.freq_hz, xtol=5.0)
    assert found.layer is Layer.ES
    assert found.freq_hz == pytest.approx(expected, rel=2e-5)  # muf.rel_tol is 1e-5


@pytest.mark.slow
def test_the_long_steps_do_not_miss_the_thin_layer():
    """Each ray traced again with the usual short steps turns at the same height and lands at the receiver."""
    table = oblique_ionogram(medium("tilt"), [8e6], mode="X", **PATH)
    assert table["layer"].tolist() == ["Es", "F"]
    for el, az, apex in zip(table["elevation_deg"], table["azimuth_deg"], table["apex_km"], strict=True):
        ray = trace_one(medium("tilt"), 8e6, el, az, mode=Mode.X, **TX)
        assert ray.meta["apex_km"] == pytest.approx(apex, abs=0.01)
        assert float(geo.distance_km(PATH["rx_lat_deg"], PATH["rx_lon_deg"], ray.lat_deg[-1], ray.lon_deg[-1])) < 0.05


@pytest.mark.slow
@pytest.mark.parametrize(("shape", "mode"), [("level", "O"), ("tilt", "X")])
def test_rays_through_sporadic_e_are_those_of_the_search_in_three_dimensions(shape, mode):
    table = oblique_ionogram(medium(shape), [8e6], mode=mode, **PATH)
    expected = home(medium(shape), 8e6, mode=Mode(mode), **PATH)
    assert table["layer"].tolist() == ["Es", "F"]
    assert len(expected) == 2
    for k, h in enumerate(sorted(expected, key=lambda h: h.elevation_deg)):
        assert table["elevation_deg"][k] == pytest.approx(h.elevation_deg, abs=5e-3)
        assert table["group_path_km"][k] == pytest.approx(h.ray.group_path_km[-1], abs=0.05)


@pytest.mark.slow
def test_nine_rays_by_way_of_a_rippled_layer():
    """The angles are those that `home` gave on 2026-12-24 in five minutes, too long to repeat here."""
    table = oblique_ionogram(medium("rippled"), [8e6], mode="X", **PATH)
    es = [20.416, 21.309, 23.452, 25.613, 27.589, 27.827, 31.358, 33.132, 33.294]
    np.testing.assert_allclose(table["elevation_deg"], [*es, 51.517], atol=2e-3)
    assert table["layer"].tolist() == ["Es"] * 9 + ["F"]
