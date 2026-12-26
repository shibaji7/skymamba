# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Waves against finite differences and simple facts about how they move."""

import numpy as np
import pytest

from skymamba.contracts import Structure, thin_layers
from skymamba.errors import InputError
from skymamba.ionosphere.structures.wave import ConcentricWave, TravellingWave
from skymamba.tools import geo

COMMON = {"amplitude": 0.3, "wavelength_km": 300.0, "period_s": 1200.0, "lat_deg": 35.0, "lon_deg": -100.0}
WAVES = [
    TravellingWave(**COMMON, azimuth_deg=160.0, tilt_deg=40.0, envelope_km=(280.0, 60.0), phase_deg=25.0),
    ConcentricWave(**COMMON, tilt_deg=-20.0, envelope_km=(280.0, 60.0), phase_deg=25.0),
]


@pytest.mark.parametrize("wave", WAVES, ids=["straight", "rings"])
def test_gradient_and_rate_are_the_derivatives(wave):
    rng = np.random.default_rng(0)
    lat, lon, alt, t = rng.uniform(25, 45, 300), rng.uniform(-115, -85, 300), rng.uniform(150, 450, 300), 777.0
    s = wave.state(lat, lon, alt, t)
    f = lambda a, b, h, u: wave.state(a, b, h, u).factor  # noqa: E731
    e, per_rad = 1e-4, 1 / (6371.0 + alt)
    east = (f(lat, lon + e, alt, t) - f(lat, lon - e, alt, t)) / (2 * np.radians(e)) * per_rad / np.cos(np.radians(lat))
    north = (f(lat + e, lon, alt, t) - f(lat - e, lon, alt, t)) / (2 * np.radians(e)) * per_rad
    up = (f(lat, lon, alt + 0.01, t) - f(lat, lon, alt - 0.01, t)) / 0.02
    size = np.abs(s.grad_factor_km).max()
    np.testing.assert_allclose(s.grad_factor_km, np.stack([east, north, up], -1), atol=1e-6 * size)
    np.testing.assert_allclose(s.dfactor_dt_s, (f(lat, lon, alt, t + 0.01) - f(lat, lon, alt, t - 0.01)) / 0.02, atol=1e-9)
    assert (s.added_ne_m3 == 0).all() and (s.grad_added_m3_km == 0).all() and (s.dadded_dt_m3_s == 0).all()
    assert isinstance(wave, Structure) and np.abs(s.factor - 1).max() <= 0.3


def test_a_crest_moves_in_the_direction_given():
    wave = TravellingWave(**COMMON, azimuth_deg=70.0)
    assert wave.speed_m_s == 250.0
    for minutes in (0, 10, 45):
        lat, lon = geo.destination(35, -100, 70, 0.250 * 60 * minutes)
        assert wave.state(lat, lon, 300, 60.0 * minutes).factor == pytest.approx(1.3, abs=1e-12)
    lat, lon = geo.destination(35, -100, 70, 150.0)  # half a wavelength ahead: a trough
    assert wave.state(lat, lon, 300).factor == pytest.approx(0.7, abs=1e-12)


def test_a_front_leans_forward_by_the_tilt_and_comes_down():
    wave = TravellingWave(**COMMON, azimuth_deg=0.0, tilt_deg=30.0)
    lat, _ = geo.destination(35, -100, 0, 50.0 * np.tan(np.radians(30)))
    assert wave.state(lat, -100, 350).factor == pytest.approx(1.3, abs=1e-12)  # the crest 50 km higher is further ahead
    later = wave.state(35, -100, 300 - 0.25 * 60 / np.tan(np.radians(30)), 60.0).factor
    assert later == pytest.approx(1.3, abs=1e-12)  # above one place it moves down


def test_envelope():
    wave = TravellingWave(**COMMON, envelope_km=(250.0, 40.0))
    np.testing.assert_allclose(wave.state(35, -100, [250, 290, 210]).factor - 1, 0.3 * np.array([1, np.exp(-0.5), np.exp(-0.5)]))


def test_rings_are_round_largest_at_two_wavelengths_and_fall_as_the_root_of_the_distance():
    wave = ConcentricWave(**COMMON)
    lat, lon = geo.destination(35, -100, np.arange(0, 360, 30.0), 600.0)
    np.testing.assert_allclose(wave.state(lat, lon, 300).factor, 1.3, atol=1e-9)
    far = [geo.destination(35, -100, 90, d) for d in (6000.0, 12000.0)]
    size = [wave.state(*p, 300).factor - 1 for p in far]  # whole numbers of wavelengths: crests
    assert size[0] / size[1] == pytest.approx(np.sqrt(2), rel=0.01)
    centre = wave.state(35, -100, 300)
    assert centre.factor == pytest.approx(1.0, abs=1e-12) and np.abs(centre.grad_factor_km).max() < 1e-9


@pytest.mark.parametrize(
    "bad",
    [
        {"amplitude": 1.0},
        {"amplitude": -0.1},
        {"wavelength_km": 0.0},
        {"period_s": -1.0},
        {"tilt_deg": 90.0},
        {"envelope_km": (300.0, 0.0)},
        {"lat_deg": 100.0},
        {"lat_deg": np.nan},
        {"lon_deg": np.nan},
        {"azimuth_deg": np.inf},
        {"reference_km": np.nan},
        {"phase_deg": np.nan},
        {"envelope_km": (np.nan, 50.0)},
    ],
)
def test_bad_waves_are_refused(bad):
    with pytest.raises(InputError):
        TravellingWave(**{**COMMON, **bad})


def test_a_wave_is_a_thin_layer_only_if_its_vertical_wavelength_is_short():
    assert thin_layers(TravellingWave(**{**COMMON, "tilt_deg": 45.0})) == ()
    steep = {**COMMON, "wavelength_km": 10.0, "tilt_deg": -np.degrees(np.arctan(5.0)), "envelope_km": (120.0, 5.0)}
    for kind in (TravellingWave, ConcentricWave):
        (layer,) = thin_layers(kind(**steep))
        assert layer.scale_km == pytest.approx(2.0 / (2 * np.pi))  # vertical wavelength 10 km / 5
        assert layer.bottom_km <= 105.0 and layer.top_km >= 135.0
        (everywhere,) = thin_layers(kind(**{**steep, "envelope_km": None}))
        assert everywhere.bottom_km <= 60.0 and everywhere.top_km >= 1000.0
        assert thin_layers(kind(**{**steep, "amplitude": 0.0})) == ()
