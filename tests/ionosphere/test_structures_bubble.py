# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Plasma bubbles."""

import time
from dataclasses import replace

import numpy as np
import pytest

from skymamba.contracts import Structure, thin_layers
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.bubble import PlasmaBubble, bubble_train
from skymamba.ionosphere.structures.irregularity import IrregularityField, PowerLawSpectrum
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.parameters import load_parameters

from . import structures_reference as ref

ANCHOR = {"lon_deg": -76.0, "equator_lat_deg": -11.0, "declination_deg": -7.0}
DIPOLE = (-11.0, -76.0, -7.0)  # the same, in the order of the reference geometry
BUBBLE = PlasmaBubble(**ANCHOR, tilt_west_deg=20.0, drift_m_s=130.0)
TO_THE_GROUND = replace(BUBBLE, foot_km=None)  # follows the field line all the way
RB = ref.RE + 525.0


def equator(east_km, alt_km, dipole=DIPOLE, radius=RB):
    """Geographic positions on the magnetic equator, from the reference geometry."""
    east_km, alt_km = np.broadcast_arrays(np.asarray(east_km, float), np.asarray(alt_km, float))
    return ref.field_line(alt_km.ravel(), 0.0, np.degrees(east_km.ravel() / radius), *dipole)


def sample(n, seed=0):
    rng = np.random.default_rng(seed)
    apex, m, e = rng.uniform(200.0, 900.0, n), rng.uniform(-20.0, 20.0, n), rng.uniform(-2.0, 2.0, n)
    lat, lon, alt = ref.field_line(apex, m, e, *DIPOLE)
    keep = alt > 80.0
    return lat[keep], lon[keep], alt[keep]


@pytest.mark.parametrize("bubble", [BUBBLE, bubble_train(BUBBLE, 3, 130.0)])
def test_gradient_and_rate_equal_differences_everywhere(bubble):
    lat, lon, alt = sample(30000)
    s = bubble.state(lat, lon, alt, 200.0)
    grad, rate = ref.numerical_derivatives(lambda *a: bubble.state(*a).factor, lat, lon, alt, 200.0, 2e-3, 0.02)
    assert ((s.factor < 1.0) & (s.factor > 0.0101)).sum() > 1000 and (s.factor == 1.0).sum() > 3000
    assert np.abs(s.grad_factor_km - grad).max() < 1e-7 * np.abs(s.grad_factor_km).max()
    assert np.abs(s.dfactor_dt_s - rate).max() < 1e-7 * np.abs(s.dfactor_dt_s).max()
    assert not s.added_ne_m3.any() and not s.grad_added_m3_km.any()


def test_gradient_equals_differences_across_the_corners_of_the_ramps():
    b = PlasmaBubble(**ANCHOR)
    corners = np.concatenate([v + np.linspace(-0.01, 0.01, 41) for v in (-60.0, -50.0, -40.0, 40.0, 60.0)])
    heights = np.concatenate([v + np.linspace(-0.01, 0.01, 41) for v in (225.0, 275.0, 775.0, 825.0)])
    east = np.concatenate([corners, np.zeros(heights.size)])
    lat, lon, alt = equator(east, np.concatenate([np.full(corners.size, 500.0), heights]))
    s = b.state(lat, lon, alt)
    grad, _ = ref.numerical_derivatives(lambda *a: b.state(*a).factor, lat, lon, alt, 0.0, 2e-3, 1.0)
    assert np.abs(s.grad_factor_km - grad).max() < 1e-7 * 0.99 / b.wall_gradient_km


def test_factor_is_the_same_along_a_dipole_field_line():
    m = np.linspace(-30.0, 30.0, 61)
    seen = []
    for apex in (255.0, 400.0, 520.0, 790.0):
        for east_deg in (-0.4, 0.0, 0.35):
            f = TO_THE_GROUND.state(*ref.field_line(apex, m, east_deg, *DIPOLE)).factor
            np.testing.assert_allclose(f, f[30], atol=1e-11)
            seen.append(f[30])
    assert np.ptp(seen) > 0.9


def test_gradient_is_across_the_field():
    m, step = np.linspace(-15.0, 15.0, 31), 1e-4
    for apex, east_km in [(255.0, 95.0), (525.0, -50.0), (790.0, -100.0)]:
        line = [ref.field_line(apex, m + d, np.degrees(east_km / RB), *DIPOLE) for d in (-step, 0.0, step)]
        (lat0, lon0, alt0), (lat, lon, alt), (lat1, lon1, alt1) = line
        r = ref.RE + alt
        north, east = np.radians(lat1 - lat0) * r, np.radians(lon1 - lon0) * r * np.cos(np.radians(lat))
        along = np.stack([east, north, alt1 - alt0], axis=-1)
        along /= np.linalg.norm(along, axis=-1, keepdims=True)
        grad = TO_THE_GROUND.state(lat, lon, alt).grad_factor_km
        assert np.linalg.norm(grad, axis=-1).min() > 1e-3
        assert np.abs(np.sum(grad * along, axis=-1)).max() < 1e-8


def test_width_depth_wall_and_heights_are_as_asked():
    b = PlasmaBubble(**ANCHOR, depth=0.95, width_km=80.0, wall_km=12.0, bottom_km=300.0, top_km=700.0, cap_km=40.0)

    def factor(east, alt):
        return b.state(*equator(east, alt, radius=ref.RE + 500.0)).factor

    np.testing.assert_allclose(factor([-34.0, 0.0, 34.0], 500.0), 0.05, atol=1e-12)
    np.testing.assert_allclose(factor([-40.0, 40.0], 500.0), 1 - 0.95 / 2, atol=1e-9)
    np.testing.assert_array_equal(factor([-46.01, 46.01], 500.0), 1.0)
    for alt, expected in [(300.0, 0.525), (320.0, 0.05), (680.0, 0.05), (700.0, 0.525), (279.99, 1.0), (720.01, 1.0)]:
        np.testing.assert_allclose(factor(0.0, alt), expected, atol=1e-9)
    x = np.linspace(30.0, 50.0, 20001)
    steepest = np.abs(np.gradient(factor(x, 500.0), x)).max()
    assert 0.95 / steepest == pytest.approx(b.wall_gradient_km, rel=1e-6)


def test_tilt_is_the_angle_in_the_equatorial_plane():
    def centre(alt):
        """Angle to the east of the middle of the two half-depth points."""
        east = np.linspace(-90.0, 90.0, 36001)
        inside = east[BUBBLE.state(*equator(east, alt)).factor < 1 - BUBBLE.depth / 2]
        return 0.5 * (inside[0] + inside[-1]) / RB

    low, high = (np.array([(ref.RE + h) * np.cos(centre(h)), (ref.RE + h) * np.sin(centre(h))]) for h in (520.0, 530.0))
    up, east = high - low
    assert np.degrees(np.arctan2(-east, up)) == pytest.approx(20.0, abs=0.05)


def test_drift_carries_the_bubble_along_the_magnetic_equator():
    lat, lon, alt = sample(5000, seed=2)
    t = 5400.0
    # magnetic north is 7 degrees west of north at the anchor, so magnetic east is at azimuth 83
    lat2, lon2 = ref.carried(lat, lon, -11.0, -76.0, 83.0, 0.130 * t / RB)
    np.testing.assert_allclose(BUBBLE.state(lat2, lon2, alt, t).factor, BUBBLE.state(lat, lon, alt).factor, atol=1e-10)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_train_is_the_product_of_single_bubbles(count):
    lat, lon, alt = sample(20000, seed=3)
    product = np.ones(lat.size)
    for i in range(count):
        back = ref.carried(lat, lon, -11.0, -76.0, 83.0, -(i - (count - 1) / 2) * 140.0 / RB)
        product *= BUBBLE.state(*back, alt).factor
    np.testing.assert_allclose(bubble_train(BUBBLE, count, 140.0).state(lat, lon, alt).factor, product, atol=1e-10)


def test_factor_is_never_negative_and_finite_everywhere():
    lat, lon = np.meshgrid(np.linspace(-90.0, 90.0, 181), np.linspace(-180.0, 180.0, 361))
    b = PlasmaBubble(0.0, depth=1.0, width_km=3000.0, wall_km=1500.0)
    for alt in (0.0, 300.0, 1000.0):
        s = b.state(lat, lon, alt)
        assert s.factor.min() >= 0.0 and s.factor.max() <= 1.0 and np.isfinite(s.grad_factor_km).all()
    east = np.linspace(-1000.0, 1000.0, 20001)
    assert b.state(*equator(east, 525.0, dipole=(0.0, 0.0, 0.0))).factor.min() == 0.0


def test_background_layer_bubble_and_irregularities_together():
    bubble = PlasmaBubble(**ANCHOR, drift_m_s=100.0)
    noise = IrregularityField.in_bubble(bubble, 7, rms=0.3, spectrum=PowerLawSpectrum(outer_km=10.0, inner_km=2.0))
    # field lines with an apex above 250 km reach the E region about 8 degrees from the magnetic equator
    layer = SporadicELayer(-2.0, -77.0, length_km=300.0, width_km=300.0, billow_amplitude_km=1.0, drift_m_s=50.0)
    background = ChapmanLayer(peak_ne_m3=1e12, peak_km=350.0, scale_km=50.0)
    medium = PerturbedMedium(background, [bubble, noise, layer])
    rng = np.random.default_rng(1)
    f_region = sample(4000, seed=8)
    e_region = rng.uniform(-3.0, -1.0, 4000), rng.uniform(-78.0, -76.0, 4000), rng.uniform(102.0, 108.0, 4000)
    for lat, lon, alt in (f_region, e_region):
        s = medium.state(lat, lon, alt, 60.0)
        parts = [x.state(lat, lon, alt, 60.0) for x in (bubble, noise, layer)]
        expected = background.state(lat, lon, alt).ne_m3 * parts[0].factor * parts[1].factor + parts[2].added_ne_m3
        np.testing.assert_allclose(s.ne_m3, expected, rtol=1e-13)
        assert s.ne_m3.min() >= 0.0
        grad, rate = ref.numerical_derivatives(lambda *a: medium.state(*a).ne_m3, lat, lon, alt, 60.0, 2e-3, 0.02)
        assert np.abs(grad - s.grad_ne_m3_km).max() < 1e-5 * np.abs(s.grad_ne_m3_km).max()
        assert np.abs(rate - s.dne_dt_m3_s).max() < 1e-5 * np.abs(s.dne_dt_m3_s).max()
    assert thin_layers(medium) == tuple(x.thin_layers()[0] for x in (background, bubble, noise, layer))


def test_defaults_come_from_the_parameters():
    b = PlasmaBubble(10.0)
    assert isinstance(b, Structure)
    assert (b.depth, b.width_km, b.reference_km) == (0.99, 100.0, 525.0)
    changed = PlasmaBubble.from_parameters(load_parameters(overrides={"bubble.width_km": 60}), lon_deg=10.0, depth=0.5)
    assert (changed.width_km, changed.depth) == (60.0, 0.5)
    assert b.state(np.zeros((2, 1)), np.zeros(3), 300.0).grad_factor_km.shape == (2, 3, 3)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"depth": 1.2}, "depth"),
        ({"width_km": 0.0}, "width_km"),
        ({"wall_km": 200.0}, "wall_km"),
        ({"top_km": 260.0}, "top_km"),
        ({"tilt_west_deg": 85.0}, "tilt_west_deg"),
        ({"equator_lat_deg": np.inf}, "equator_lat_deg"),
        ({"count": 0}, "count"),
        ({"count": 1.5}, "count"),
        ({"count": 2}, "spacing_km"),
        ({"count": 2, "spacing_km": 110.0}, "overlap"),
    ],
)
def test_bad_input(bad, message):
    with pytest.raises(InputError, match=message):
        PlasmaBubble(**({"lon_deg": 0.0} | bad))


@pytest.mark.slow
def test_speed():
    lat, lon, alt = sample(5000)
    start = time.process_time()
    for _ in range(100):
        BUBBLE.state(lat, lon, alt, 10.0)
    assert (
        100 * lat.size / (time.process_time() - start) > 2e5
    )  # points per second; several million on a free machine, 0.6 million seen on a busy one
