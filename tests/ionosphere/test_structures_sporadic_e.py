# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Sporadic-E layers."""

import time

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.contracts import Structure, thin_layers
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import EpsteinLayer
from skymamba.ionosphere.structures.sporadic_e import PowerLawSpectrum, RandomModulation, SporadicELayer, WaveModulation
from skymamba.parameters import load_parameters
from skymamba.units import plasma_frequency_hz

from . import structures_reference as ref

SPECTRUM = PowerLawSpectrum(outer_km=20.0, inner_km=2.0, index=2.0)
WAVES = WaveModulation([0.5, 0.3, 0.2], [30.0, 17.0, 55.0], [0.0, 60.0, 130.0], [0.0, 40.0, 90.0])
FULL = {
    "lat_deg": 40.0,
    "lon_deg": -105.0,
    "foEs_hz": 6e6,
    "height_km": 105.0,
    "thickness_km": 1.5,
    "thickness_below": 0.35,
    "length_km": 120.0,
    "width_km": 60.0,
    "azimuth_deg": 35.0,
    "edge_km": 12.0,
    "tilt_deg": 1.0,
    "tilt_azimuth_deg": 70.0,
    "billow_amplitude_km": 0.8,
    "billow_wavelength_km": 11.0,
    "billow_azimuth_deg": 150.0,
    "billow_phase_deg": 25.0,
    "drift_m_s": 80.0,
    "drift_azimuth_deg": 220.0,
    "rise_m_s": -1.0,
}
R0 = ref.RE + 105.0


def points(n, seed=1, half_km=90.0, lat0=40.0, lon0=-105.0):
    rng = np.random.default_rng(seed)
    lat = lat0 + np.degrees(rng.uniform(-half_km, half_km, n) / R0)
    lon = lon0 + np.degrees(rng.uniform(-half_km, half_km, n) / R0 / np.cos(np.radians(lat0)))
    return lat, lon, rng.uniform(101.0, 109.0, n)


@pytest.mark.parametrize("modulation", [None, WAVES, RandomModulation(3, 0.8, SPECTRUM)])
def test_gradient_and_rate_equal_differences_everywhere(modulation):
    layer = SporadicELayer(**FULL, modulation=modulation)
    lat, lon, alt = points(20000)
    t = 300.0
    s = layer.state(lat, lon, alt, t)
    grad, rate = ref.numerical_derivatives(lambda *a: layer.state(*a).added_ne_m3, lat, lon, alt, t, 2e-3, 0.02)
    assert np.count_nonzero(s.added_ne_m3) > 5000 and np.count_nonzero(s.added_ne_m3 == 0.0) > 3000
    scale = np.abs(s.grad_added_m3_km).max()
    # the curvature jumps at the peak when the halves differ, so the points whose stencil crosses the peak are left to the next test
    away = np.abs(s.grad_added_m3_km[:, 2]) > 0.02 * s.added_ne_m3
    away |= s.added_ne_m3 == 0.0
    assert away.mean() > 0.99
    assert np.abs(s.grad_added_m3_km - grad)[away].max() < 1e-6 * scale
    assert np.abs(s.dadded_dt_m3_s - rate)[away].max() < 1e-6 * np.abs(s.dadded_dt_m3_s).max()
    assert (s.factor == 1.0).all() and not s.grad_factor_km.any() and not s.dfactor_dt_s.any()


def test_gradient_equals_differences_across_the_edges_and_the_peak():
    layer = SporadicELayer(40.0, 10.0, length_km=80.0, edge_km=10.0, azimuth_deg=0.0, thickness_km=1.0)
    x = np.concatenate([v + np.linspace(-0.01, 0.01, 81) for v in (35.0, 40.0, 45.0)])
    lat = 40.0 + np.degrees(x / R0)
    s = layer.state(lat, 10.0, 105.2)
    grad, _ = ref.numerical_derivatives(lambda *a: layer.state(*a).added_ne_m3, lat, 10.0, np.full(x.size, 105.2), 0.0, 2e-3, 1.0)
    assert np.abs(grad - s.grad_added_m3_km).max() < 1e-6 * np.abs(s.grad_added_m3_km).max()
    z = 105.0 + np.linspace(-0.01, 0.01, 81)
    s = layer.state(40.0, 10.0, z)
    grad, _ = ref.numerical_derivatives(lambda *a: layer.state(*a).added_ne_m3, 40.0, 10.0, z, 0.0, 2e-3, 1.0)
    assert np.abs(grad[:, 2] - s.grad_added_m3_km[:, 2]).max() < 1e-4 * layer.added_peak_ne_m3


def test_peak_plasma_frequency_is_foes():
    z = np.linspace(95.0, 115.0, 20001)
    ne = SporadicELayer(0.0, 0.0, foEs_hz=5.2e6, height_km=104.0, length_km=50.0, width_km=30.0).state(0.0, 0.0, z).added_ne_m3
    assert plasma_frequency_hz(ne.max()) == pytest.approx(5.2e6, rel=1e-12)
    assert z[ne.argmax()] == pytest.approx(104.0, abs=1e-9)
    # over a background: densities add, or foEs already contains it
    nb = 1.0e11
    over = SporadicELayer(0.0, 0.0, foEs_hz=5.2e6).added_peak_ne_m3 + nb
    assert plasma_frequency_hz(over) == pytest.approx(np.hypot(5.2e6, plasma_frequency_hz(nb)), rel=1e-12)
    total = SporadicELayer(0.0, 0.0, foEs_hz=5.2e6, background_ne_m3=nb).added_peak_ne_m3 + nb
    assert plasma_frequency_hz(total) == pytest.approx(5.2e6, rel=1e-12)


@pytest.mark.parametrize("below", [0.5, 0.2])
def test_thickness_and_column(below):
    layer = SporadicELayer(0.0, 0.0, peak_ne_m3=3e11, thickness_km=1.3, thickness_below=below)

    def ne(z):
        return float(layer.state(0.0, 0.0, z).added_ne_m3)

    assert ne(105.0) == 3e11
    assert ne(105.0 - 1.3 * below) == pytest.approx(1.5e11, rel=1e-9) == ne(105.0 + 1.3 * (1 - below))
    column = 1e3 * sum(quad(ne, a, b, epsrel=1e-12)[0] for a, b in [(90, 105), (105, 120)])
    closed = 3e11 * 1.3e3 / np.log(1.0 + np.sqrt(2.0))  # integral of sech^2(z/a) is 2a, and its width is 2 a arccosh(sqrt 2)
    assert column == pytest.approx(closed, rel=1e-9)
    assert layer.column_m2 == pytest.approx(closed, rel=1e-12)


def test_is_the_epstein_layer():
    z = np.linspace(100.0, 110.0, 101)
    scale = 1.0 / (2.0 * np.arccosh(np.sqrt(2.0)))
    same = EpsteinLayer(peak_ne_m3=2e11, peak_km=105.0, scale_km=scale).state(0.0, 0.0, z)
    s = SporadicELayer(0.0, 0.0, peak_ne_m3=2e11, thickness_km=1.0).state(0.0, 0.0, z)
    np.testing.assert_allclose(s.added_ne_m3, same.ne_m3, rtol=1e-12)
    np.testing.assert_allclose(s.grad_added_m3_km, same.grad_ne_m3_km, rtol=1e-11, atol=1.0)


def peak_height(layer, lat, lon, t=0.0):
    """Height of the peak found from the state alone: the zero of the vertical gradient, by bisection."""
    low, high = np.full(np.shape(lat), 60.0), np.full(np.shape(lat), 150.0)
    for _ in range(60):
        mid = 0.5 * (low + high)
        rising = layer.state(lat, lon, mid, t).grad_added_m3_km[..., 2] > 0
        low, high = np.where(rising, mid, low), np.where(rising, high, mid)
    return 0.5 * (low + high)


def test_tilt_and_billows_on_the_sphere():
    lat, lon, _ = points(500, half_km=400.0, lat0=60.0, lon0=170.0)
    tilted = SporadicELayer(60.0, 170.0, thickness_km=40.0, tilt_deg=1.5, tilt_azimuth_deg=70.0)
    along, _ = ref.along_track(60.0, 170.0, 70.0, lat, lon)
    np.testing.assert_allclose(peak_height(tilted, lat, lon), 105.0 + np.tan(np.radians(1.5)) * R0 * along, atol=1e-8)
    billows = SporadicELayer(
        60.0, 170.0, thickness_km=40.0, billow_amplitude_km=2.0, billow_wavelength_km=25.0, billow_azimuth_deg=200.0
    )
    along, _ = ref.along_track(60.0, 170.0, 200.0, lat, lon)
    expected = 105.0 + 2.0 * np.sin(2 * np.pi * R0 * along / 25.0)
    np.testing.assert_allclose(peak_height(billows, lat, lon), expected, atol=1e-8)


def test_patch_is_as_large_as_asked_and_oriented():
    layer = SporadicELayer(35.0, 20.0, peak_ne_m3=1.0, length_km=200.0, width_km=80.0, edge_km=20.0, azimuth_deg=30.0)

    def cover(azimuth, km):
        return layer.state(*ref.destination(35.0, 20.0, azimuth, km / R0), 105.0).added_ne_m3

    for azimuth, half in [(30.0, 100.0), (210.0, 100.0), (120.0, 40.0), (300.0, 40.0)]:
        np.testing.assert_allclose(cover(azimuth, half), 0.5, atol=1e-9)
        np.testing.assert_allclose(cover(azimuth, half - 10.0), 1.0, atol=1e-9)
        assert cover(azimuth, half + 10.001) == 0.0


def test_drift_carries_the_pattern_over_the_sphere():
    lat, lon, alt = points(3000)
    t = 3600.0
    for modulation in (WAVES, RandomModulation(5, 1.0, SPECTRUM)):
        layer = SporadicELayer(**FULL, modulation=modulation)
        before = layer.state(lat, lon, alt, 0.0)
        lat2, lon2 = ref.carried(lat, lon, 40.0, -105.0, 220.0, 0.080 * t / R0)
        after = layer.state(lat2, lon2, alt - 1e-3 * t, t)
        np.testing.assert_allclose(after.added_ne_m3, before.added_ne_m3, atol=1e-9 * layer.added_peak_ne_m3)


def test_waves_have_the_direction_and_wavelength_asked_for():
    layer = SporadicELayer(0.0, 0.0, peak_ne_m3=1.0, azimuth_deg=20.0, modulation=WaveModulation([1.0], [30.0], [40.0]))
    km = np.linspace(0.0, 90.0, 181)
    along = layer.state(*ref.destination(0.0, 0.0, 60.0, km / R0), 105.0).added_ne_m3
    np.testing.assert_allclose(along, 1.0 + np.cos(2 * np.pi * km / 30.0), atol=2e-3)
    across = layer.state(*ref.destination(0.0, 0.0, 150.0, km / R0), 105.0).added_ne_m3
    np.testing.assert_allclose(across, 2.0, atol=2e-3)


def test_density_is_never_negative():
    lat, lon, alt = points(200000, half_km=2000.0)
    for m in (WAVES, WaveModulation([0.7, 0.2, 0.1], [9.0, 5.0, 3.0], [0, 1, 2]), RandomModulation(1, 5.0, SPECTRUM)):
        ne = SporadicELayer(40.0, -105.0, modulation=m).state(lat, lon, alt).added_ne_m3
        assert ne.min() >= 0.0 and np.isfinite(ne).all()


def test_random_patches_have_mean_one_and_the_rms_asked_for():
    x = np.linspace(-80.0, 80.0, 161)[:-1]
    lat, lon = np.meshgrid(np.degrees(x / R0), np.degrees(x / R0))
    values = [
        SporadicELayer(0.0, 0.0, peak_ne_m3=1.0, modulation=RandomModulation(s, 0.6, SPECTRUM)).state(lat, lon, 105.0).added_ne_m3
        for s in range(40)
    ]
    means, squares = np.mean(values, axis=(1, 2)), np.mean((np.array(values) - 1.0) ** 2, axis=(1, 2))
    for sample, expected in [(means, 1.0), (squares, 0.36)]:
        error = sample.std(ddof=1) / np.sqrt(len(sample))
        assert error < 0.05 and abs(sample.mean() - expected) < 3.5 * error


def outside(low, high, n, rng):
    """Heights outside a range, most of them close to it."""
    gap = rng.exponential(2.0, n)
    return np.where(rng.random(n) < 0.5, low - gap, high + gap)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"thickness_below": 0.2, "thickness_km": 0.4},
        {"billow_amplitude_km": 2.0, "billow_wavelength_km": 12.0, "billow_azimuth_deg": 77.0},
        {"drift_m_s": 150.0, "drift_azimuth_deg": 30.0, "rise_m_s": -0.8, "rise_time_s": 7200.0},
        {"tilt_deg": 3.0, "tilt_azimuth_deg": 65.0, "length_km": 300.0, "width_km": 150.0, "edge_km": 1.0, "azimuth_deg": 20.0},
        {"tilt_deg": -2.0, "tilt_azimuth_deg": 200.0, "length_km": 4000.0, "width_km": 3000.0, "edge_km": 1.0},
        FULL | {"edge_km": 1.0},
    ],
)
def test_nothing_is_left_outside_the_declared_heights(options):
    layer = SporadicELayer(**({"lat_deg": 40.0, "lon_deg": -105.0} | options))
    (thin,) = thin_layers(layer)
    rng = np.random.default_rng(6)
    largest = 0.0
    for t in np.linspace(-1.0, 1.0, 7) * layer.rise_time_s:
        # everywhere in the patch, with many points in its corners, or within 500 km
        half = [500.0 if size is None else 0.5 * size for size in (layer.length_km, layer.width_km)]
        x, y = (h * np.clip(rng.uniform(-1.3, 1.3, 40000), -1, 1) for h in half)
        lat, lon = ref.destination(40.0, -105.0, layer.azimuth_deg + np.degrees(np.arctan2(y, x)), np.hypot(x, y) / R0)
        lat, lon = ref.carried(lat, lon, 40.0, -105.0, layer.drift_azimuth_deg, layer.drift_m_s * 1e-3 * t / R0)
        low, high = max(thin.bottom_km, 10.0), thin.top_km
        largest = max(largest, layer.state(lat, lon, outside(low, high, lat.size, rng), t).added_ne_m3.max())
        inside = layer.state(lat, lon, rng.uniform(low, high, lat.size), t).added_ne_m3
        assert inside.max() > 0.9 * layer.added_peak_ne_m3  # the points do meet the layer
    assert 0.0 < largest < 0.01 * layer.added_peak_ne_m3


def test_declared_heights_are_tight():
    """The ends of the range are reached to within 5 % of its width."""
    billows = SporadicELayer(10.0, 0.0, billow_amplitude_km=2.0, billow_wavelength_km=40.0)
    tilted = SporadicELayer(10.0, 0.0, tilt_deg=2.0, tilt_azimuth_deg=40.0, length_km=300.0, width_km=200.0, edge_km=1.0)
    rising = SporadicELayer(10.0, 0.0, rise_m_s=1.0)
    x = np.linspace(-1.0, 1.0, 401)
    east, north = np.meshgrid(100.4 * x, 150.4 * x)
    lat, lon = ref.destination(10.0, 0.0, np.degrees(np.arctan2(east, north)), np.hypot(east, north) / R0)
    three = np.arccosh(10.0)  # sech^2 is 0.01 there: 2.99 scales
    for layer, times in [(billows, [0.0]), (tilted, [0.0]), (rising, [-3600.0, 3600.0])]:
        (thin,) = layer.thin_layers()
        peaks = np.array([peak_height(layer, lat, lon, t) for t in times])
        width, rounding = thin.top_km - thin.bottom_km, 1e-9
        assert -rounding <= peaks.min() - three * thin.scale_km - thin.bottom_km < 0.05 * width
        assert -rounding <= thin.top_km - peaks.max() - three * thin.scale_km < 0.05 * width
        assert thin.scale_km == pytest.approx(1.0 / 1.762747174, rel=1e-9)


def test_unlimited_tilted_layer_covers_all_heights_it_reaches():
    layer = SporadicELayer(0.0, 0.0, tilt_deg=1.0, width_km=100.0)
    (thin,) = layer.thin_layers()
    lon = np.linspace(-179.9, 179.9, 2001)
    layer = SporadicELayer(0.0, 0.0, tilt_deg=1.0, tilt_azimuth_deg=90.0, azimuth_deg=90.0, width_km=100.0)
    assert layer.thin_layers() == (thin,)
    expected = 105.0 + np.tan(np.radians(1.0)) * R0 * np.radians(lon)
    above_ground = expected > 0.0
    assert (layer.state(0.0, lon, expected).added_ne_m3 > 0.99 * layer.added_peak_ne_m3).all()
    assert thin.bottom_km == 0.0 and expected[above_ground].max() < thin.top_km < expected.max() + 3.0


def test_a_rising_layer_refuses_times_that_the_declared_heights_do_not_cover():
    layer = SporadicELayer(0.0, 0.0, rise_m_s=1.0)
    with pytest.raises(InputError, match="rise_time_s"):
        layer.state(0.0, 0.0, 105.0, 3601.0)
    SporadicELayer(0.0, 0.0, drift_m_s=50.0).state(0.0, 0.0, 105.0, 1e6)


def test_defaults_and_shapes():
    layer = SporadicELayer(0.0, 0.0)
    assert isinstance(layer, Structure)
    assert layer.foEs_hz == 4.5e6 and layer.thickness_km == 1.0
    params = load_parameters(overrides={"sporadic_e.foEs_hz": 7e6, "sporadic_e.thickness_km": 2.0})
    changed = SporadicELayer.from_parameters(params, lat_deg=0.0, lon_deg=0.0)
    assert (changed.foEs_hz, changed.thickness_km) == (7e6, 2.0)
    given = SporadicELayer.from_parameters(params, lat_deg=0.0, lon_deg=0.0, peak_ne_m3=1e11, thickness_km=0.6)
    assert (given.added_peak_ne_m3, given.thickness_km) == (1e11, 0.6)
    s = layer.state(np.zeros((3, 1)), np.zeros(4), 105.0)
    assert s.added_ne_m3.shape == (3, 4) and s.grad_added_m3_km.shape == (3, 4, 3)
    assert layer.state(0.0, 0.0, 105.0).added_ne_m3.shape == ()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"lat_deg": 91.0}, "lat_deg"),
        ({"lon_deg": np.nan}, "lon_deg"),
        ({"foEs_hz": -1.0}, "foEs_hz"),
        ({"foEs_hz": 5e6, "peak_ne_m3": 1e11}, "peak_ne_m3 alone"),
        ({"foEs_hz": 1e6, "background_ne_m3": 1e11}, "background_ne_m3"),
        ({"thickness_km": 0.0}, "thickness_km"),
        ({"thickness_below": 1.0}, "thickness_below"),
        ({"tilt_deg": 80.0}, "tilt_deg"),
        ({"length_km": 5.0, "edge_km": 10.0}, "length_km"),
        ({"width_km": -5.0}, "width_km"),
        ({"height_km": "105"}, "height_km"),
    ],
)
def test_bad_input(bad, message):
    with pytest.raises(InputError, match=message):
        SporadicELayer(**({"lat_deg": 0.0, "lon_deg": 0.0} | bad))


def test_bad_modulation():
    with pytest.raises(InputError, match="negative"):
        WaveModulation([0.7, 0.5], [10.0, 10.0], [0.0, 0.0])
    with pytest.raises(InputError, match="per wave"):
        WaveModulation([0.7], [10.0, 10.0], [0.0])
    with pytest.raises(InputError, match="positive wavelengths"):
        WaveModulation([0.7], [0.0], [0.0])
    with pytest.raises(InputError, match="rms"):
        RandomModulation(1, 0.0, SPECTRUM)


@pytest.mark.slow
def test_speed():
    lat, lon, alt = points(5000)
    layer = SporadicELayer(**FULL)
    start = time.process_time()
    for _ in range(100):
        layer.state(lat, lon, alt, 10.0)
    assert (
        5e5 / (time.process_time() - start) > 2e5
    )  # points per second; several million on a free machine, 0.6 million seen on a busy one
