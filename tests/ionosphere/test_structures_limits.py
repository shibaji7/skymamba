# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Where the structures end, what they declare to the solvers, and what they refuse."""

import numpy as np
import pytest

from skymamba.contracts import thin_layers
from skymamba.errors import InputError
from skymamba.ionosphere.structures.bubble import PlasmaBubble, bubble_train
from skymamba.ionosphere.structures.irregularity import IrregularityField, PowerLawSpectrum
from skymamba.ionosphere.structures.sporadic_e import RandomModulation, SporadicELayer, WaveModulation

from . import structures_reference as ref

R0 = ref.RE + 105.0
COARSE = PowerLawSpectrum(outer_km=10.0, inner_km=1.0, index=2.0)


def on_equator(east_km, alt_km, reference_km):
    east_km, alt_km = np.broadcast_arrays(np.asarray(east_km, float), np.asarray(alt_km, float))
    return ref.field_line(alt_km.ravel(), 0.0, np.degrees(east_km.ravel() / (ref.RE + reference_km)), 0.0, 0.0, 0.0)


def correlation(a, b):
    return abs(np.corrcoef(a.ravel(), b.ravel())[0, 1])


# --- random patterns do not repeat


def test_bubbles_of_a_row_have_different_irregularities():
    train = bubble_train(PlasmaBubble(0.0), 3, 400.0)
    field = IrregularityField.in_bubble(train, 1, "inside", spectrum=COARSE)
    x, z = np.meshgrid(np.arange(-38.0, 38.0, 0.7), np.arange(300.0, 700.0, 0.7))
    left, middle, right = (field.state(*on_equator(x + s, z, 525.0)).factor for s in (-400.0, 0.0, 400.0))
    # about 76 x 400 km / (5 km)^2 independent patches: chance correlations are near 0.03
    assert max(correlation(left, middle), correlation(middle, right), correlation(left, right)) < 0.15


@pytest.mark.parametrize("axis", ["along", "across"])
def test_no_lag_brings_the_pattern_back(axis):
    field = IrregularityField(3, 0.0, spectrum=COARSE)
    x, z = np.meshgrid(np.arange(0.0, 100.0, 1.0), np.arange(200.0, 300.0, 1.0))
    here = field.state(*on_equator(x, z, 400.0)).factor
    for lag in np.arange(60.0, 241.0, 5.0):
        moved = (x + lag, z) if axis == "along" else (x, z + lag)
        assert correlation(here, field.state(*on_equator(*moved, 400.0)).factor) < 0.35, lag


def test_random_patches_do_not_repeat():
    layer = SporadicELayer(0.0, 0.0, peak_ne_m3=1.0, modulation=RandomModulation(1, 0.5, COARSE))
    x, y = np.meshgrid(np.arange(0.0, 100.0, 1.0), np.arange(0.0, 100.0, 1.0))
    here = layer.state(np.degrees(y / R0), np.degrees(x / R0), 105.0).added_ne_m3
    for lag in np.arange(60.0, 241.0, 5.0):
        there = layer.state(np.degrees(y / R0), np.degrees((x + lag) / R0), 105.0).added_ne_m3
        assert correlation(here, there) < 0.35, lag


# --- feet of a bubble


def test_the_e_region_keeps_its_density_unless_the_foot_is_switched_off():
    lat = np.linspace(7.0, 14.0, 71)
    for alt in (90.0, 110.0, 130.0):
        assert (PlasmaBubble(0.0).state(lat, 0.0, alt).factor == 1.0).all()
        assert PlasmaBubble(0.0, foot_km=None).state(lat, 0.0, alt).factor.min() < 0.0101
    b = PlasmaBubble(0.0, foot_km=160.0, foot_ramp_km=30.0, depth=0.9)
    lat = np.full(3, 9.0)
    np.testing.assert_allclose(b.state(lat, 0.0, [144.9, 160.0, 175.1]).factor, [1.0, 0.55, 0.1], atol=1e-12)


# --- rows that go round the Earth


@pytest.mark.parametrize(
    ("bubble", "count", "spacing"),
    [
        ({}, 150, 300.0),
        ({"tilt_west_deg": 45.0}, 144, 299.0),
        ({"width_km": 44000.0}, 1, 1e5),
    ],
)
def test_a_row_must_fit_around_the_earth(bubble, count, spacing):
    with pytest.raises(InputError, match="around the Earth"):
        bubble_train(PlasmaBubble(0.0, **bubble), count, spacing)


def test_the_longest_tilted_row_does_not_jump_on_the_far_side():
    circumference = 2 * np.pi * (ref.RE + 525.0)
    count = int((circumference - 120.0 - 600.0) // 299.0) + 1
    row = bubble_train(PlasmaBubble(0.0, tilt_west_deg=45.0), count, 299.0)
    z = np.linspace(200.0, 850.0, 651)
    assert (row.state(0.0, 180.0 - 1e-9, z).factor == row.state(0.0, -180.0 + 1e-9, z).factor).all()
    lon = np.linspace(-180.0, 180.0, 40001)
    f = row.state(0.0, lon, 525.0).factor < 0.5
    assert np.count_nonzero(np.diff(f.astype(int)) == 1) == count


# --- heights and scales declared to the solvers


@pytest.mark.parametrize(
    "modulation",
    [WaveModulation([0.6, 0.4], [30.0, 11.0], [0.0, 50.0]), RandomModulation(2, 0.3, COARSE), RandomModulation(2, 1.0, COARSE)],
)
def test_a_modulated_layer_leaves_nothing_outside(modulation):
    layer = SporadicELayer(0.0, 0.0, modulation=modulation)
    (thin,) = thin_layers(layer)
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(-4.0, 4.0, (2, 400000))
    for alt in (thin.bottom_km, thin.top_km):
        assert layer.state(lat, lon, alt).added_ne_m3.max() < 0.01 * layer.added_peak_ne_m3


def steepest_scales(value, gradient):
    """Largest value divided by the steepest gradient, along the ground and in height."""
    return value.max() / np.linalg.norm(gradient[..., :2], axis=-1).max(), value.max() / np.abs(gradient[..., 2]).max()


@pytest.mark.parametrize(
    "options",
    [
        {"billow_amplitude_km": 2.0, "billow_wavelength_km": 5.0},
        {"tilt_deg": 30.0, "length_km": 60.0, "width_km": 60.0},
        {"length_km": 60.0, "width_km": 60.0, "edge_km": 2.0},
        {"modulation": WaveModulation([1.0], [6.0], [20.0])},
        {"modulation": RandomModulation(1, 0.3, COARSE)},
    ],
)
def test_layer_declares_its_shortest_scales(options):
    layer = SporadicELayer(0.0, 0.0, **options)
    (thin,) = thin_layers(layer)
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(-0.35, 0.35, (2, 400000))
    s = layer.state(lat, lon, rng.uniform(max(thin.bottom_km, 90.0), min(thin.top_km, 120.0), lat.size))
    along, height = steepest_scales(s.added_ne_m3, s.grad_added_m3_km)
    assert thin.horizontal_scale_km <= along
    assert thin.scale_km <= height < 1.6 * thin.scale_km
    if "modulation" not in options:
        assert along < 2.1 * thin.horizontal_scale_km


def test_level_layer_and_unknown_modulation_declare_no_horizontal_scale():
    class Mine:
        def __call__(self, x, y):
            return np.ones(x.shape), np.zeros(x.shape), np.zeros(x.shape)

    class Declared(Mine):
        shortest_km = 0.7
        largest = 4.0

    assert thin_layers(SporadicELayer(0.0, 0.0))[0].horizontal_scale_km == np.inf
    (plain,) = thin_layers(SporadicELayer(0.0, 0.0, modulation=Mine()))
    (known,) = thin_layers(SporadicELayer(0.0, 0.0, modulation=Declared()))
    assert plain.horizontal_scale_km == np.inf and known.horizontal_scale_km == 0.7 and known.top_km > plain.top_km


@pytest.mark.parametrize(
    "options",
    [
        {"foot_km": None, "wall_km": 5.0},
        {"foot_km": None, "wall_km": 100.0, "cap_km": 4.0},
        {"foot_km": None, "wall_km": 10.0, "cap_km": 200.0, "tilt_west_deg": 60.0},
        {"foot_ramp_km": 5.0},
    ],
)
def test_bubble_declares_its_shortest_scales(options):
    b = PlasmaBubble(0.0, **options)
    (thin,) = thin_layers(b)
    rng = np.random.default_rng(1)
    n = 600000
    alt = rng.uniform(0.0, 860.0, n)
    apex = np.maximum(rng.uniform(200.0, 860.0, n), alt + 1e-6)
    lat = np.degrees(np.arccos(np.sqrt((ref.RE + alt) / (ref.RE + apex)))) * rng.choice([-1, 1], n)
    s = b.state(lat, rng.uniform(-5.0, 5.0, n), alt)
    outside = (alt < thin.bottom_km) | (alt > thin.top_km)
    assert (s.factor[outside] == 1.0).all()
    along, height = steepest_scales(b.depth * (s.factor < 1.0), s.grad_factor_km)
    # each scale is the shortest of several; two slopes can meet at one point and add up
    assert 0.5 * thin.horizontal_scale_km < along and 0.5 * thin.scale_km < height
    assert min(along / thin.horizontal_scale_km, height / thin.scale_km) < 1.3


def test_irregularities_declare_the_edges_of_their_envelope_only():
    """Inside, the error control of a solver follows them; declaring them would shorten the steps at these heights everywhere on Earth."""
    assert thin_layers(IrregularityField(1, 0.0)) == ()
    bubble = PlasmaBubble(0.0)
    (edges,) = thin_layers(bubble)
    assert thin_layers(IrregularityField.in_bubble(bubble, 1, spectrum=COARSE, region="inside")) == (edges,)
    (walls,) = thin_layers(IrregularityField.in_bubble(bubble, 1, spectrum=COARSE, region="walls"))
    assert (walls.bottom_km, walls.top_km) == (edges.bottom_km, edges.top_km)
    assert walls.horizontal_scale_km == edges.horizontal_scale_km / 2 and walls.scale_km == edges.scale_km / 2


# --- limits and refusals


def test_irregularities_end_at_high_magnetic_latitudes():
    field = IrregularityField(1, 0.0, spectrum=COARSE)
    rng = np.random.default_rng(2)
    lat, lon = rng.uniform(-90.0, 90.0, 300000), rng.uniform(-180.0, 180.0, 300000)
    lat[:1000] = 89.99
    s = field.state(lat, lon, 300.0)
    near = np.abs(lat) < 25.0
    assert (s.factor[np.abs(lat) > 33.0] == 1.0).all()
    assert np.abs(s.grad_factor_km).max() < 2.0 * np.abs(s.grad_factor_km[near]).max()


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: SporadicELayer(0.0, 0.0, modulation=3), "modulation"),
        (lambda: IrregularityField(1, 0.0, envelope=3), "envelope"),
        (lambda: RandomModulation(-1, 0.5, COARSE), "seed"),
        (lambda: RandomModulation(1, 0.5, 3), "spectrum"),
        (lambda: IrregularityField(1, 0.0, spectrum=3), "spectrum"),
        (lambda: SporadicELayer(0.0, 0.0).state(95.0, 0.0, 100.0), "latitude"),
        (lambda: PlasmaBubble(0.0).state([0.0, -95.0], 0.0, 100.0), "latitude"),
        (lambda: IrregularityField(1, 0.0).state(95.0, 0.0, 100.0), "latitude"),
        (lambda: PowerLawSpectrum(tile_outer_scales=1.0), "tile_outer_scales"),
    ],
)
def test_bad_input_is_refused(make, message):
    with pytest.raises(InputError, match=message):
        make()
