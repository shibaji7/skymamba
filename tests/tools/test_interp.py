# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Interpolation helpers."""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from skymamba.tools.interp import HermiteTable, KnownShare, LinearTable, interp_in_groups, limited_slopes, time_bracket


def test_a_smooth_curve_keeps_the_slopes_of_the_cubic_spline():
    x = np.sort(np.random.default_rng(0).uniform(0, 3, 40))
    f = np.exp(x)
    np.testing.assert_allclose(limited_slopes(x, f), CubicSpline(x, f)(x, 1), rtol=1e-12)


def test_a_quadratic_is_exact_also_at_its_maximum():
    x = np.array([0.0, 1.0, 2.5, 3.0, 4.2])
    np.testing.assert_allclose(limited_slopes(x, 5 - (x - 2.4) ** 2), -2 * (x - 2.4), atol=1e-12)


@pytest.mark.parametrize(("stretch", "ends"), [(1.0, True), (1.28, True), (1.6, False)])
@pytest.mark.parametrize("phase", np.linspace(0, 2 * np.pi, 65)[:-1])
def test_fourth_order_up_to_the_ends_wherever_the_peaks_are(stretch, ends, phase):
    """Peaks in the first and last cells too: with these phases some lie there."""
    worst = []
    for n in (41, 81):
        steps = np.where(np.arange(n - 1) % 2, stretch, 1.0)
        x = np.r_[0.0, np.cumsum(steps)] / steps.sum() * 6.0
        p = np.linspace(0, 6, 4001) if ends else np.linspace(x[1], x[-2], 4001)
        worst.append(np.abs(HermiteTable([x], np.sin(x + phase))(p)[0] - np.sin(p + phase)).max())
    assert worst[0] < 1e-4 and np.log2(worst[0] / worst[1]) > 3.5


def test_a_step_is_not_overshot():
    x = np.arange(12.0)
    curve = HermiteTable([x], np.where(x < 6, 0.0, 1.0))
    value, _ = curve(np.linspace(0, 11, 2001))
    assert value.min() >= 0.0 and value.max() <= 1.0 + 4 * np.finfo(float).eps


def test_two_equal_levels_get_a_bulge_only_when_asked():
    x, f = np.arange(8.0), np.array([0.0, 0, 0, 5, 5, 0, 0, 0])
    points = np.linspace(0, 7, 701)
    assert HermiteTable([x], f)(points)[0].max() > 5.5
    assert HermiteTable([x], f, smooth_change=1.0)(points)[0].max() == pytest.approx(5.0, abs=1e-12)


def test_two_nodes_give_a_line_and_the_line_goes_on_below():
    value, slope = HermiteTable([np.array([1.0, 3.0])], np.array([2.0, 6.0]))(np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(value, [0, 2, 4, 6])
    np.testing.assert_allclose(slope, 2)


def test_periodic_axis_is_smooth_where_it_closes():
    x = np.linspace(0, 2 * np.pi, 41)
    curve = HermiteTable([x], np.sin(x - 0.3), periodic=[True])
    value, slope = curve(np.array([0.0, 2 * np.pi]))
    np.testing.assert_allclose(slope, np.cos(0.3), atol=3e-5)
    np.testing.assert_allclose(value, -np.sin(0.3))


def test_a_product_of_quadratics_in_three_axes_is_exact():
    axes = [np.array([0.0, 1, 2.5, 4]), np.linspace(-1, 1, 5), np.array([0.0, 0.5, 2, 3, 3.5])]
    f = lambda x, y, z: (x + 5) * (y + 4) * (z + 6)  # noqa: E731
    table = HermiteTable(axes, f(*np.meshgrid(*axes, indexing="ij")))
    p = np.random.default_rng(1).uniform([[0], [-1], [0]], [[4], [1], [3.5]], (3, 9000))  # more than one chunk
    value, dx, dy, dz = table(*p)
    x, y, z = p
    np.testing.assert_allclose(value, f(*p), rtol=1e-12)
    np.testing.assert_allclose(dx, (y + 4) * (z + 6), rtol=1e-10)
    np.testing.assert_allclose(dy, (x + 5) * (z + 6), rtol=1e-10)
    np.testing.assert_allclose(dz, (x + 5) * (y + 4), rtol=1e-10)


def test_nodes_without_a_value_do_not_count():
    x = np.arange(12.0)
    known = ~np.isin(x, [0, 1, 6])
    f = np.where(known, (x - 4) ** 2, 1e30)
    value, slope = HermiteTable([x], f, known=known)(np.r_[np.linspace(2, 5, 50), np.linspace(7, 11, 50)])
    p = np.r_[np.linspace(2, 5, 50), np.linspace(7, 11, 50)]
    np.testing.assert_allclose(value, (p - 4) ** 2, atol=1e-12)
    np.testing.assert_allclose(slope, 2 * (p - 4), atol=1e-12)


def test_the_known_share_steps_smoothly_from_one_to_zero():
    known = np.array([[True, False], [True, True], [True, True]])
    share, (dx, dy) = KnownShare([np.array([0.0, 2, 3]), np.array([0.0, 1])], known)(
        np.array([0.0, 0, 1, 2.5, 0]), np.array([0.0, 1, 1, 0.3, 0.25])
    )
    np.testing.assert_allclose(share, [1, 0, 0.5, 1, 1 - (3 / 16 - 2 / 64)])
    np.testing.assert_allclose(dx, [0, 0, 0.75, 0, 0], atol=1e-15)
    np.testing.assert_allclose(dy, [0, 0, 0, 0, -6 * 0.25 * 0.75], atol=1e-15)


def test_linear_table_is_exact_for_a_linear_field_and_holds_the_edge():
    axes = [np.array([0.0, 1, 3]), np.array([10.0, 20])]
    x, y = np.meshgrid(*axes, indexing="ij")
    table = LinearTable(axes, np.stack([2 * x + y, x - y], axis=-1))
    np.testing.assert_allclose(table(np.array([0.5, 2.0, 9.0]), np.array([12.0, 19.0, 0.0])), [[13, -11.5], [23, -17], [16, -7]])


def test_time_weights():
    t = np.array([0.0, 10.0, 30.0])
    assert time_bracket(t, 2.5) == (0, 0.25) and time_bracket(t, 25.0) == (1, 0.75) and time_bracket(t, 30.0) == (1, 1.0)


def test_curves_in_groups_are_kept_apart():
    group = np.array([0, 0, 0, 1, 1])
    x, f = np.array([1.0, 2, 4, 0, 3]), np.array([10.0, 20, 40, 5, 8])
    at = interp_in_groups(group, x, f, np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([1.0, 3, 4, 0.5, 0, 1, 3, 3.5]))
    np.testing.assert_allclose(at, [10, 30, 40, np.nan, 5, 6, 8, np.nan])
