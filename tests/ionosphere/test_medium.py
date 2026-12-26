# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Gridded media against the formulas they were sampled from."""

import warnings

import numpy as np
import pytest

from skymamba.contracts import Medium, ThinLayer, thin_layers
from skymamba.errors import ConfigError, GridError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.medium import GridMedium, ProfileMedium, SliceMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.parameters import default_parameters
from skymamba.tools import geo

PEAK = 1.0e12
LAYER = ChapmanLayer(peak_ne_m3=PEAK)


def sampled(medium, lat, lon, alt, **kw):
    grid = np.meshgrid(lat, lon, alt, indexing="ij")
    return GridMedium(lat, lon, alt, medium.state(*grid).ne_m3, **kw)


def random_points(lat, lon, alt, n=4000, seed=0):
    return np.random.default_rng(seed).uniform([[lat[0]], [lon[0]], [alt[0]]], [[lat[1]], [lon[1]], [alt[1]]], (3, n))


def errors(a, b):
    return np.array([np.abs(a.ne_m3 - b.ne_m3).max(), np.abs(a.grad_ne_m3_km - b.grad_ne_m3_km).max()]) / PEAK


def test_chapman_layer_fourth_and_third_order():
    p = random_points((-5, 5), (170, 190), (100, 600))
    e = np.array(
        [
            errors(ProfileMedium(z, LAYER.profile(z)[0]).state(*p), LAYER.state(*p))
            for z in (np.arange(80, 641, d) for d in (20.0, 10.0, 5.0))
        ]
    )
    order = np.log2(e[:-1] / e[1:])
    assert (order[:, 0] > 3.7).all() and (order[:, 1] > 2.7).all()
    assert e[1, 0] < 5e-6  # the number given in the documentation


def test_disturbed_layer_converges_in_three_dimensions():
    wave = TravellingWave(amplitude=0.2, wavelength_km=600, period_s=1800, lat_deg=0, lon_deg=180, tilt_deg=30, azimuth_deg=50)
    truth = PerturbedMedium(LAYER, [wave])
    p = random_points((-3, 3), (177, 183), (120, 500))
    e = []
    for f in (1, 2, 4):
        m = sampled(truth, np.linspace(-4, 4, 12 * f + 1), np.linspace(176, 184, 12 * f + 1), np.arange(80, 601, 20 / f))
        got, want = m.state(*p), truth.state(*p)
        e.append(
            [np.sqrt(np.mean((got.ne_m3 - want.ne_m3) ** 2)), np.sqrt(np.mean((got.grad_ne_m3_km - want.grad_ne_m3_km) ** 2))]
        )
    order = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    assert (order[:, 0] > 3.5).all() and (order[:, 1] > 2.5).all()


def jagged():
    lat, lon, alt = np.linspace(-10, 10, 7), np.linspace(20, 50, 9), np.r_[90.0, 95, 102, 110, 130, 160, 220, 300, 420]
    ne = 10 ** np.random.default_rng(5).uniform(8, 12, (7, 9, 9))
    return lat, lon, alt, ne


def test_gradient_is_the_derivative_of_the_density_even_when_the_slopes_are_limited():
    lat, lon, alt, ne = jagged()
    m = GridMedium(lat, lon, alt, ne)
    p = random_points((-9.9, 9.9), (20.1, 49.9), (86, 419), 3000)  # from inside the fade under the lowest level
    s = m.state(*p)
    e = 1e-5
    per_km = np.degrees(1 / (6371.0 + p[2]))
    scale = [per_km / np.cos(np.radians(p[0])), per_km, 1.0]
    for component, axis in ((0, 1), (1, 0), (2, 2)):
        d = np.zeros((3, 1))
        d[axis] = e
        slope = (m.state(*(p + d)).ne_m3 - m.state(*(p - d)).ne_m3) / (2 * e) * scale[component]
        np.testing.assert_allclose(s.grad_ne_m3_km[:, component], slope, atol=1e-5 * np.abs(slope).max(), rtol=1e-4)


def test_density_stays_positive_and_a_sharp_layer_does_not_grow():
    alt = np.arange(90.0, 141.0, 2.0)
    ne = np.where(np.abs(alt - 111) <= 1.0, 1e11, 1e9)  # two levels: the case that a plain spline makes 2.4 times too dense
    got = ProfileMedium(alt, ne).state(0, 0, np.linspace(90, 140, 5001)).ne_m3
    assert got.min() >= 1e9 * (1 - 1e-12) and got.max() <= 1e11 * (1 + 1e-12)
    lat, lon, z, wild = jagged()
    assert GridMedium(lat, lon, z, wild).state(*random_points((-10, 10), (20, 50), (90, 420), 50000)).ne_m3.min() > 0


def random_curve(rng, spacing, decades, n):
    x = np.r_[0.0, np.cumsum(5 * spacing ** rng.uniform(-0.5, 0.5, n - 1))]
    log = np.cumsum(rng.uniform(-decades, decades, n))
    return x, 1e11 * 10 ** (log - log.max())


def largest_excess(ne):
    """What the documentation allows in each cell, in the logarithm: a quarter of the larger change at a node, if it is below ln 2."""
    change = np.abs(np.diff(np.log(ne)))
    inner = np.maximum(
        change[:-1], change[1:]
    )  # an end node counts the changes of its cell and the next, but not with three levels
    at_node = np.r_[inner[0], inner, inner[-1]] if len(ne) > 3 else np.r_[0, inner, 0]
    at_node = np.where(at_node < np.log(2), at_node, 0.0)
    return np.maximum(at_node[:-1], at_node[1:]) / 4


@pytest.mark.parametrize("axis", ["profile", "lat", "lon", "range"])
@pytest.mark.parametrize("decades", [0.05, 0.3, 1.0, 3.0])
@pytest.mark.parametrize("spacing", [1, 2, 4, 20])
def test_no_cell_goes_far_above_or_below_its_two_levels(axis, decades, spacing):
    rng = np.random.default_rng([spacing, int(100 * decades)])
    z = np.array([200.0, 300.0])
    tiny = {"params": default_parameters().with_overrides({"density_grid.floor_ne_m3": 1e-30})}  # no level counts as empty
    for k in range(200 if axis == "profile" else 40):
        n = 2 + k % 8
        x, ne = random_curve(rng, spacing, decades, n)
        fine = (x[:-1, None] + np.diff(x)[:, None] * np.linspace(0, 1, 41)).ravel()
        both = np.stack([ne, ne], axis=-1)
        if axis == "profile":
            got = ProfileMedium(100 + x, ne, **tiny).state(0, 0, 100 + fine)
        elif axis == "lat":
            got = GridMedium(x / 5, [0, 1], z, np.stack([both, both], axis=1), **tiny).state(fine / 5, 0.5, 250)
        elif axis == "lon":
            got = GridMedium([0, 1], x / 5, z, np.stack([both, both]), **tiny).state(0.5, fine / 5, 250)
        else:
            got = SliceMedium(0, 0, 90, x, z, both, **tiny).state(0, np.degrees(fine / 6371.0) * (1 - 1e-13), 250)
        cells = np.log(got.ne_m3.reshape(n - 1, 41))
        low, high = np.sort([np.log(ne[:-1]), np.log(ne[1:])], axis=0)
        allowed = largest_excess(ne) + 1e-9
        assert (cells.max(axis=1) - high <= allowed).all() and (low - cells.min(axis=1) <= allowed).all()
        assert allowed.max() < np.log(1.19)


def test_the_end_cell_of_an_uneven_profile():
    """Found by the check: 1.27 times the upper level."""
    s = ProfileMedium([100, 115.02, 134.19], [1.37e9, 3.93e10, 6.09e10]).state(0, 0, np.linspace(115.02, 134.19, 500))
    assert s.ne_m3.max() <= 6.09e10 * (1 + 1e-12)


def test_a_zero_density_is_allowed():
    assert ProfileMedium([100, 200, 300], [0, 0, 0]).state(0, 0, 200).ne_m3 <= 1.0


FIRST_CELLS = [1e-6, 0.01, 0.1, 1 / 3, 0.9, 1.0, 1.1, 3.0, 100.0, 1e6]


@pytest.mark.parametrize("change", FIRST_CELLS)
def test_the_fade_never_exceeds_the_lowest_level(change):
    alt = np.array([100.0, 110, 120, 130, 140])
    ne = 1e11 * np.array([1.0, change, 2 * change, 5 * change, 10 * change])
    m = ProfileMedium(alt, ne)
    z = np.linspace(89, 101, 24001)
    s = m.state(0, 0, z)
    under = s.ne_m3[z < 100]
    assert under.max() <= 1e11 * (1 + 1e-12) and (np.diff(under) >= -1e-3).all()  # it only falls downward
    jump = np.abs(np.diff(s.grad_ne_m3_km[:, 2])).max()
    assert jump < 0.02 * np.abs(s.grad_ne_m3_km[:, 2]).max()  # the gradient has no jump
    np.testing.assert_allclose(m.state(0, 0, alt).ne_m3, ne, rtol=1e-12)


def test_the_fade_never_exceeds_the_lowest_level_in_three_dimensions():
    lat, lon, alt, ne = jagged()
    for seed in range(5):
        wild = ne * 10 ** np.random.default_rng(seed).uniform(-3, 3, ne.shape)
        m = GridMedium(lat, lon, alt, wild)
        p = random_points((-10, 10), (20, 50), (84, 90), 20000, seed)
        assert (m.state(*p).ne_m3 <= m.state(p[0], p[1], 90.0).ne_m3 * (1 + 1e-12)).all()


def e_and_f(alt):
    """A smooth E and F region on a weak background."""
    e, f = (alt - 110) / 8, (alt - 300) / 50
    return 1.2e11 * np.exp(0.5 * (1 - e - np.exp(-e))) + 1e12 * np.exp(0.5 * (1 - f - np.exp(-f))) + 3e9


def test_zeros_at_the_bottom_are_the_bottom_of_the_grid():
    alt = np.arange(60.0, 601, 10)
    cut = ProfileMedium(alt, np.where(alt < 90, 0, e_and_f(alt)))
    short = ProfileMedium(alt[3:], e_and_f(alt[3:]))
    z = np.linspace(80, 600, 5201)
    a, b = cut.state(0, 0, z), short.state(0, 0, z)
    np.testing.assert_allclose(a.ne_m3, b.ne_m3, rtol=1e-9)
    np.testing.assert_allclose(a.grad_ne_m3_km, b.grad_ne_m3_km, atol=1e-9 * PEAK)
    wrong = np.abs(a.ne_m3 / e_and_f(z) - 1)
    assert wrong[(z >= 100) & (z <= 110)].max() < 0.01 and wrong[(z >= 120) & (z <= 130)].max() < 1e-3
    assert (cut.state(0, 0, [60, 71, 80]).ne_m3 == 0).all()


def test_each_column_starts_where_its_density_starts():
    lat, lon, alt = np.arange(0.0, 6), np.arange(10.0, 17), np.arange(60.0, 401, 10)
    first = np.random.default_rng(3).integers(2, 6, (6, 7))
    ne = np.where(np.arange(len(alt)) < first[..., None], 0, e_and_f(alt))
    m = GridMedium(lat, lon, alt, ne)
    z = np.linspace(60, 400, 3401)
    for i, j in ((0, 0), (2, 3), (5, 6), (3, 1)):
        k = first[i, j]
        alone = ProfileMedium(alt[k:], e_and_f(alt[k:])).state(0, 0, z)
        s = m.state(lat[i], lon[j], z)
        np.testing.assert_allclose(s.ne_m3, alone.ne_m3, rtol=1e-9, atol=1)
        np.testing.assert_allclose(s.grad_ne_m3_km[:, 2], alone.grad_ne_m3_km[:, 2], atol=1e-9 * PEAK)
    p = random_points((0, 5), (10, 16), (120, 400))  # above every zero nothing is disturbed
    np.testing.assert_allclose(m.state(*p).ne_m3, e_and_f(p[2]), rtol=0.03)


@pytest.mark.parametrize("wraps", [False, True])
def test_a_hole_does_not_disturb_the_density_beside_it(wraps):
    lat, lon, alt = np.arange(0.0, 4), np.arange(0, 360, 10.0) if wraps else np.arange(0.0, 200, 10), np.arange(100.0, 401, 20)
    of_lon = lambda x: 1e11 * np.exp(np.sin(np.radians(x)))  # noqa: E731
    ne = np.broadcast_to(of_lon(lon)[None, :, None], (4, len(lon), len(alt))).copy()
    ne[:, 5] = 0.0
    m = GridMedium(lat, lon, alt, ne)
    x = np.r_[np.linspace(0, 40, 401), np.linspace(60, 185, 1251), *([np.linspace(185, 360, 1751)] if wraps else [])]
    s = m.state(1.5, x, 250.0)
    np.testing.assert_allclose(s.ne_m3, of_lon(x), rtol=2e-3)
    want = of_lon(x) * np.cos(np.radians(x)) / (6621.0 * np.cos(np.radians(1.5)))
    np.testing.assert_allclose(s.grad_ne_m3_km[:, 0], want, atol=0.03 * np.abs(want).max())
    hole = m.state(1.5, np.linspace(40, 60, 401), 250.0)
    assert hole.ne_m3[200] == 0.0 and hole.ne_m3.max() < 1.05 * of_lon(60.0)


def test_zeros_anywhere_keep_the_gradient_exact_and_continuous():
    lat, lon, alt, ne = jagged()
    ne = np.where(np.random.default_rng(8).uniform(size=ne.shape) < 0.3, 0, ne)
    ne[3, 4] = 0.0  # a whole column
    ne[:, :, -1] = 0.0
    m = GridMedium(lat, lon, alt, ne)
    grid = np.meshgrid(lat, lon, alt, indexing="ij")
    np.testing.assert_allclose(m.state(*grid).ne_m3, ne, rtol=1e-12)
    assert (m.state(*grid).grad_ne_m3_km[ne == 0] == 0).all()
    lat_, lon_, z = random_points((-9.9, 9.9), (20.1, 49.9), (86, 419), 3000)
    s, e = m.state(lat_, lon_, z), 1e-5
    slope = (m.state(lat_, lon_, z + e).ne_m3 - m.state(lat_, lon_, z - e).ne_m3) / (2 * e)
    np.testing.assert_allclose(s.grad_ne_m3_km[:, 2], slope, atol=1e-5 * np.abs(slope).max(), rtol=1e-4)
    for level in alt[1:-1]:
        a, b = m.state(lat_, lon_, level - 1e-8), m.state(lat_, lon_, level + 1e-8)
        np.testing.assert_allclose(a.grad_ne_m3_km, b.grad_ne_m3_km, atol=1e-5 * np.abs(b.grad_ne_m3_km).max())


@pytest.mark.parametrize("step", [5.0, 2.0])
def test_a_parabolic_layer_with_zeros_around_it(step):
    alt = np.arange(100, 500.1, step)
    layer = lambda z: PEAK * np.maximum(1 - ((z - 303) / 100) ** 2, 0)  # noqa: E731
    z = np.linspace(100, 500, 40001)
    s = ProfileMedium(alt, layer(alt)).state(0, 0, z)
    assert np.abs(s.ne_m3 - layer(z)).max() < 0.02 * PEAK * step / 5  # 7.3 % at 5 km when zeros were read as 1 m^-3


def test_below_the_grid_and_outside():
    m = sampled(LAYER, [0, 5, 10], [350, 355, 360, 365], np.arange(200.0, 401, 10))
    s = m.state([5, 5, 5, 60, 60, 5, 5], [355, 355, 0, 355, 355, 7, 355], [0, 190, 300, 0, 300, 300, 401])
    np.testing.assert_array_equal(np.isnan(s.ne_m3), [False, False, False, True, True, True, True])
    np.testing.assert_array_equal(np.isnan(s.grad_ne_m3_km[:, 1]), np.isnan(s.ne_m3))
    assert s.ne_m3[0] == s.ne_m3[1] == 0.0 and (s.grad_ne_m3_km[1] == 0).all()
    at = lambda h: m.state(5, 355, h)  # noqa: E731
    for edge in (190.0, 200.0):  # density and gradient are continuous at both ends of the fade
        a, b = at(edge - 1e-7), at(edge + 1e-7)
        assert abs(a.ne_m3 - b.ne_m3) < 1e-7 * PEAK
        np.testing.assert_allclose(a.grad_ne_m3_km, b.grad_ne_m3_km, atol=1e-7 * PEAK)


def test_nan_positions_give_nan():
    m = sampled(LAYER, [0, 5], [0, 5], np.arange(200.0, 401, 10))
    assert np.isnan(m.state([np.nan, 1, 1], [1, np.nan, 1], [300, 300, np.nan]).ne_m3).all()
    assert np.isnan(ProfileMedium([100, 200], [1e9, 1e9]).state(np.nan, 0, 150).ne_m3)


@pytest.mark.parametrize("height", [50.0, 0.0, 300.0])
def test_places_that_do_not_exist_give_nan_at_every_height(height):
    media = [
        sampled(LAYER, [0, 5], [0, 5], np.arange(200.0, 401, 10), b_enu_t=(0, 1e-5, 0), nu_hz=1.0),
        ProfileMedium([200, 300, 400], [1e9, 1e9, 1e9], b_enu_t=(0, 1e-5, 0), nu_hz=1.0),
        SliceMedium(0, 0, 90, [0, 500], [200, 400], np.ones((2, 2)), b_enu_t=(0, 1e-5, 0), nu_hz=1.0),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for m in media:
            s = m.state([np.nan, 91, -90.1, 0, 0, 0], [1, 1, 1, np.nan, np.inf, 1], [height] * 5 + [np.nan])
            for a in (s.ne_m3, s.grad_ne_m3_km, s.dne_dt_m3_s, s.nu_hz, s.b_t):
                assert np.isnan(a).all()


def around(lat, lon):
    return PEAK * (1 + 0.5 * np.cos(np.radians(lat)) * np.cos(np.radians(lon - 40)))


@pytest.mark.parametrize("lon", [np.arange(0, 360, 5.0), np.arange(-180, 181, 5.0), np.arange(-177.5, 180, 5.0)])
def test_global_grids_join_in_longitude(lon):
    lat, alt = np.linspace(-90, 90, 37), np.array([200.0, 300, 400])
    ne = np.broadcast_to(around(lat[:, None], lon)[..., None], (37, len(lon), 3))
    m = GridMedium(lat, lon, alt, ne)
    where = np.linspace(-400, 400, 1601)
    s = m.state(30.0, where, 300.0)
    np.testing.assert_allclose(s.ne_m3, around(30.0, where), rtol=1e-5)
    want = -PEAK * 0.5 * np.sin(np.radians(where - 40)) / 6671.0  # d/dlon / (r cos lat)
    np.testing.assert_allclose(s.grad_ne_m3_km[:, 0], want, atol=1e-3 * np.abs(want).max())
    pole = m.state([90, 90, -90], [0, 123, 50], 300.0)
    assert np.isfinite(pole.grad_ne_m3_km).all()
    np.testing.assert_allclose(pole.ne_m3, PEAK, rtol=1e-6)


def test_a_grid_across_the_date_line():
    lat, alt = [0.0, 10], [200.0, 300]
    ne = np.broadcast_to(np.array([1.0, 2, 3, 4])[None, :, None] * 1e11, (2, 4, 2))
    m = GridMedium(lat, [170.0, 175, -180, -175], alt, ne)
    s = m.state(5, [170, 175, 180, -180, 185, -175, 169.9, -174.9], 250).ne_m3
    np.testing.assert_allclose(s[:6], np.array([1, 2, 3, 3, 4, 4]) * 1e11, rtol=1e-12)
    assert np.isnan(s[6:]).all()


def test_linear_change_in_time_is_exact():
    lat, lon, alt, ne = jagged()
    time = np.array([0.0, 60.0, 300.0])
    m = GridMedium(lat, lon, alt, np.stack([ne, 2 * ne, 6 * ne]), time_s=time)
    still = GridMedium(lat, lon, alt, ne)
    p = random_points((-10, 10), (20, 50), (90, 420), 500)
    base = still.state(*p)
    for t in (0.0, 15.0, 60.0, 120.0, 300.0):
        s = m.state(*p, time_s=t)
        np.testing.assert_allclose(s.ne_m3, (1 + t / 60) * base.ne_m3, rtol=1e-12)
        np.testing.assert_allclose(s.grad_ne_m3_km, (1 + t / 60) * base.grad_ne_m3_km, rtol=1e-9, atol=1e-3)
        np.testing.assert_allclose(s.dne_dt_m3_s, base.ne_m3 / 60, rtol=1e-9)
    assert (base.dne_dt_m3_s == 0).all()
    assert np.isnan(m.state([0, 0], 30, [200, 10], time_s=301.0).ne_m3).all()


def test_only_a_few_time_steps_are_kept():
    ne = np.full((9, 2, 2, 3), 1e11)
    m = GridMedium([0, 1], [0, 1], [100, 200, 300], ne, time_s=np.arange(9.0), nu_hz=np.array([3.0, 2, 1]))
    for t in np.arange(8) + 0.5:
        m.state(0.5, 0.5, 150, time_s=t)
    assert len(m._tables) <= 4 and len(m._nu_tables) <= 4


def test_collision_rate_and_field():
    lat, lon, alt, ne = jagged()
    nu = 1e6 * np.exp(-(alt - 90) / 6)
    m = GridMedium(lat, lon, alt, np.stack([ne, ne]), nu_hz=nu, b_enu_t=(1e-5, 2e-5, -3e-5), time_s=[0, 10])
    s = m.state(1, 30, [40, 92.5, 101, 500], time_s=4)
    np.testing.assert_allclose(s.nu_hz[1:3], 1e6 * np.exp(-np.array([2.5, 11]) / 6), rtol=1e-12)  # exponential: exact
    assert np.isfinite(s.nu_hz[0]) and np.isnan(s.nu_hz[3])
    np.testing.assert_allclose(s.b_t[:3], np.broadcast_to([1e-5, 2e-5, -3e-5], (3, 3)))
    plain = GridMedium(lat, lon, alt, ne).state(1, 30, 100)
    assert plain.nu_hz is None and plain.b_t is None


@pytest.mark.parametrize("closed", [False, True])
def test_a_field_model_on_a_global_grid(closed):
    import datetime as dt

    field = DipoleField(dt.datetime(2020, 1, 1))
    lat, lon, alt = np.linspace(-90, 90, 91), np.arange(0, 361 if closed else 360, 2.0), np.array([100.0, 200, 300])
    ne = np.full((91, len(lon), 3), 1e11)
    p = random_points((-85, 85), (0, 360), (100, 300), 2000)
    want = field.vector_t(*p)
    got = GridMedium(lat, lon, alt, ne, b_enu_t=field).state(*p).b_t
    assert np.abs(got - want).max() < 1e-3 * np.linalg.norm(want, axis=-1).max()
    nodes = np.stack(np.broadcast_arrays(*np.meshgrid(lat, lon, alt, indexing="ij")))
    again = GridMedium(lat, lon, alt, ne, b_enu_t=field.vector_t(*nodes)).state(*p).b_t
    np.testing.assert_allclose(again, got, atol=1e-12)


def test_profile_with_field_model_and_scalar_input():
    import datetime as dt

    field = DipoleField(dt.datetime(2020, 1, 1))
    z = np.arange(80.0, 601, 5)
    m = ProfileMedium(z, LAYER.profile(z)[0], nu_hz=100.0, b_enu_t=field)
    s = m.state(40, -75, 300)
    assert isinstance(m, Medium) and s.ne_m3.shape == () and s.grad_ne_m3_km.shape == (3,) and s.nu_hz == pytest.approx(100)
    np.testing.assert_allclose(s.b_t, field.vector_t(40, -75, 300))
    np.testing.assert_allclose(m.state(np.zeros((2, 1)), np.zeros(3), 300).ne_m3, np.full((2, 3), PEAK), rtol=1e-9)


def test_slice_agrees_with_a_grid_that_varies_along_a_meridian_and_the_equator():
    alt = np.arange(200.0, 401, 5)
    along = np.linspace(-2000, 2000, 81)
    shape = lambda s: 1 + 0.4 * np.sin(s / 500)  # noqa: E731
    ne = LAYER.profile(alt)[0] * shape(along)[:, None]
    for azimuth, unit in ((0.0, 1), (90.0, 0)):
        m = SliceMedium(0, 20, azimuth, along, alt, ne)
        lat, lon = geo.destination(0, 20, azimuth, 700.0)
        s = m.state(lat, lon, 330.0)
        ne0, dne = LAYER.profile(np.array(330.0))
        assert s.ne_m3 == pytest.approx(ne0 * shape(700), rel=1e-5)
        want = np.zeros(3)
        want[unit], want[2] = ne0 * 0.4 * np.cos(1.4) / 500 * 6371 / 6701, dne * shape(700)
        np.testing.assert_allclose(s.grad_ne_m3_km, want, atol=2e-4 * np.abs(want[unit]))
        assert np.isnan(m.state(*geo.destination(0, 20, azimuth, 2001.0), 330.0).ne_m3)


def test_slice_gradient_beside_the_circle():
    alt, along = np.arange(200.0, 401, 10), np.linspace(0, 3000, 61)
    ne = LAYER.profile(alt)[0] * (1 + 0.4 * np.sin(along / 500))[:, None]
    m = SliceMedium(30, 100, 60, along, alt, ne)
    lat, lon = (float(v) for v in geo.destination(35, 112, 10, 300))
    s, e = m.state(lat, lon, 280.0), 1e-4
    north = (m.state(lat + e, lon, 280).ne_m3 - m.state(lat - e, lon, 280).ne_m3) / (2 * np.radians(e) * 6651)
    east = (m.state(lat, lon + e, 280).ne_m3 - m.state(lat, lon - e, 280).ne_m3) / (
        2 * np.radians(e) * 6651 * np.cos(np.radians(lat))
    )
    np.testing.assert_allclose(s.grad_ne_m3_km[:2], [east, north], rtol=1e-6)


GOOD = {"lat_deg": [0, 1], "lon_deg": [0, 1], "alt_km": [100, 200], "ne_m3": np.ones((2, 2, 2))}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"lat_deg": [1, 0]}, "lat_deg must increase; it does not at index 1"),
        ({"lat_deg": [0, 91]}, "between -90 and 90"),
        ({"lat_deg": [0]}, "at least two"),
        ({"lon_deg": [0, 370]}, "more than the circle"),
        ({"lon_deg": [0, np.nan]}, "NaN"),
        ({"alt_km": [100, 100]}, "alt_km must increase"),
        ({"ne_m3": np.ones((2, 2, 3))}, r"shape \(2, 2, 3\), expected \(2, 2, 2\)"),
        ({"ne_m3": np.full((2, 2, 2), np.nan)}, "8 NaN"),
        ({"ne_m3": -np.ones((2, 2, 2))}, "negative at 8 points"),
        ({"nu_hz": -1.0}, "nu_hz is negative"),
        ({"nu_hz": np.ones(3)}, "nu_hz has shape"),
        ({"b_enu_t": [1.0, 2.0]}, "b_enu_t has shape"),
        ({"time_s": [0, 1]}, "time, lat, lon, alt"),
        ({"lon_deg": [30, 20]}, "lon_deg must increase"),
        ({"alt_km": [100e3, 200e3]}, "alt_km goes up to 200000 km: is it in metres"),
        ({"b_enu_t": [1e4, 2e4, 3e4]}, "b_enu_t is up to 3.74e.04 T: is it in nT or gauss"),
        ({"b_enu_t": [0.0, 0.0, -0.5]}, "nT or gauss"),
    ],
)
def test_bad_grids_are_refused(change, message):
    with pytest.raises(GridError, match=message):
        GridMedium(**{**GOOD, **change})


def test_bad_settings_are_refused():
    with pytest.raises(ConfigError, match="free_space"):
        GridMedium(**GOOD, below="extend")
    bad = default_parameters().with_overrides({"density_grid.floor_ne_m3": 0.0})
    with pytest.raises(ConfigError, match="floor_ne_m3"):
        GridMedium(**GOOD, params=bad).state(0, 0, 150)


def test_an_irregular_state_call_gives_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GridMedium(**GOOD).state([0.5, 80], [0.5, 0.5], [150, 1e9])


def test_two_longitudes_across_the_date_line():
    m = GridMedium(**{**GOOD, "lon_deg": [175, -175]})
    np.testing.assert_array_equal(np.isnan(m.state(0.5, [180, 176, -176, 0, 170], 150).ne_m3), [False] * 3 + [True] * 2)


def test_a_slice_needs_a_place_and_a_direction():
    for bad in ((91, 0, 0), (np.nan, 0, 0), (0, 0, np.nan)):
        with pytest.raises(GridError, match="lat_deg"):
            SliceMedium(*bad, [0, 100], [100, 200], np.ones((2, 2)))


def test_fine_levels_are_declared_as_thin_layers():
    alt = np.r_[np.arange(90, 100, 5.0), np.arange(100, 110, 0.2), np.arange(110, 120, 5.0), np.arange(120, 122, 0.5), 150, 200]
    want = (ThinLayer(100.0, 110.0, 0.2), ThinLayer(120.0, 121.5, 0.5))
    ne = np.full(len(alt), 1e11)
    media = [
        ProfileMedium(alt, ne),
        GridMedium([0, 1], [0, 1], alt, np.broadcast_to(ne, (2, 2, len(alt)))),
        SliceMedium(0, 0, 90, [0, 100], alt, np.broadcast_to(ne, (2, len(alt)))),
    ]
    for m in media:
        got = thin_layers(m)
        assert len(got) == 2
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose([g.bottom_km, g.top_km, g.scale_km], [w.bottom_km, w.top_km, w.scale_km], rtol=1e-9)
    assert thin_layers(PerturbedMedium(media[0], [])) == thin_layers(media[0])
    assert thin_layers(ProfileMedium(np.arange(90, 600, 1.0), np.ones(510))) == ()


def test_thin_layers_include_the_fade_and_keep_different_spacings_apart():
    alt = np.r_[np.arange(90, 100, 0.8), np.arange(100, 102, 0.05), 110]
    first, second = thin_layers(ProfileMedium(alt, np.ones(len(alt))))
    np.testing.assert_allclose([first.bottom_km, first.top_km, first.scale_km], [89.2, 100.0, 0.4], atol=1e-9)
    np.testing.assert_allclose([second.bottom_km, second.top_km, second.scale_km], [100.0, 101.95, 0.05], atol=1e-9)
    coarse = default_parameters().with_overrides({"thin_layers.below_scale_km": 0.01})
    assert thin_layers(ProfileMedium(alt, np.ones(len(alt)), params=coarse)) == ()
