# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Interpolation on rectangular grids, in space (`HermiteTable`, `KnownShare`, `LinearTable`) and in time (`time_bracket`)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

from ..contracts import FloatArray

IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]
_CHUNK = 4096  # points evaluated together: the work arrays then stay in the processor's cache


def _minmod(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.asarray(np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0))


def limited_slopes(
    x: FloatArray, f: FloatArray, axis: int = 0, *, periodic: bool = False, smooth_change: float = np.inf
) -> FloatArray:
    """Slopes at the nodes for a piecewise-cubic curve that does not overshoot a step, and bulges by a bounded amount at a peak.

    The slopes are those of the cubic spline (error of order h^3), reduced where they would make the curve leave the range of its
    neighbours. The limit is the one of Huynh, which leaves a smooth maximum alone; a simple monotone limit (PCHIP) flattens it and
    loses two orders of accuracy there. At a smooth maximum the curve exceeds the two values of a cell by at most a quarter of the
    larger change at either node, for any spacing (see ``_slope_range``).

    Parameters
    ----------
    x
        Node positions, increasing, at least two.
    f
        Values; ``f.shape[axis] == len(x)``.
    periodic
        The last node repeats the first one, one period later.
    smooth_change
        A maximum or minimum counts as smooth only if the values next to it differ by less than this. Otherwise the curve is kept
        monotone between the nodes, because the shape of the peak is not resolved.

    References
    ----------
    Huynh, H. T. (1993), Accurate monotone cubic interpolation, SIAM J. Numer. Anal. 30, 57-100, doi:10.1137/0730004.
    """
    y = np.moveaxis(np.asarray(f, dtype=float), axis, 0)
    if len(x) == 2:  # noqa: PLR2004
        line = np.broadcast_to((y[1] - y[0]) / (x[1] - x[0]), y.shape).copy()
        return np.moveaxis(line, 0, axis)
    spline = CubicSpline(x, y, axis=0, bc_type="periodic" if periodic else "not-a-knot")
    slope = np.concatenate([spline.c[2], spline(x[-1:], 1)])
    low, high = _slope_range(x, y, periodic=periodic, smooth_change=smooth_change)
    return np.asarray(np.moveaxis(np.clip(slope, low, high), 0, axis))


def _slope_range(x: FloatArray, y: FloatArray, *, periodic: bool, smooth_change: float) -> tuple[FloatArray, FloatArray]:
    """Lowest and highest slope allowed at each node: Huynh's monotone limit, wider next to a smooth peak, with a bound on the bulge.

    A peak is smooth if the curvature has the same sign on both sides of the node. The slope may then be that of a parabola with its
    peak within half a step of the node. Without this, a peak close to a node costs one order of accuracy. An end node sees values on
    one side only: there the curvatures at the next two nodes must agree, and with three nodes in all its cell gets no bulge from it.

    The bound: let ``d`` be the change across a cell beside the node, ``h`` the width of the cell and ``D`` the larger of the two
    changes at the node (for an end node, of its cell and the next). Then the slope is at most ``max(3 d, d + D) / h`` in the direction
    of ``d`` and ``D / h`` against it; if ``D`` is not below ``smooth_change``, zero takes its place. A cubic with such slopes leaves the
    range of the two values of its cell by at most ``D / 4``. A parabola keeps its exact slopes if neighbouring steps differ by less than
    1.6 times (1.28 times where an end cell is the wider one); a peak in a cell that is wider than that is flattened.
    """
    h = np.diff(x).reshape(-1, *[1] * (y.ndim - 1))
    s = np.diff(y, axis=0) / h
    change = np.abs(np.diff(y, axis=0))

    def beside(cells: FloatArray, first: FloatArray, last: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Values of the cells to the left and to the right of every node; ``first`` and ``last`` stand for the cells that are missing."""
        return np.concatenate([first, cells]), np.concatenate([cells, last])

    if periodic:
        (s_left, s_right), (h_left, h_right), changes = (beside(a, a[-1:], a[:1]) for a in (s, h, change))
        bend = (s_right - s_left) / (h_left + h_right)
        curve = _minmod(bend[:-1], bend[1:])
        e_left, e_right = beside(curve, curve[-1:], curve[:1])
    else:
        (s_left, s_right), (h_left, h_right) = (beside(a, a[:1], a[-1:]) for a in (s, h))
        changes = beside(change, change[1:2], change[-2:-1])
        bend = np.diff(s, axis=0) / (h[1:] + h[:-1])
        curve = _minmod(bend[:-1], bend[1:])
        start, end = (curve[:1], curve[-1:]) if len(curve) else (0.0 * bend, 0.0 * bend)
        e_left, e_right = np.concatenate([start, bend[:1], curve, end]), np.concatenate([start, curve, bend[-1:], end])
    from_left, from_right = s_left + e_left * h_left, s_right - e_right * h_right
    if not periodic:
        from_left[0], from_right[-1] = from_right[0], from_left[-1]
    largest = np.maximum(*changes)
    smooth = largest < smooth_change
    peak = np.where(smooth, np.abs(_minmod(e_left, e_right)) * np.minimum(h_left, h_right), 0.0)
    range_ = np.stack([3.0 * _minmod(s_left, s_right), np.where(smooth, 1.5 * _minmod(from_left, from_right), 0.0), peak, -peak])
    low, high = range_.min(axis=0), range_.max(axis=0)
    for secant, width in ((s_left, h_left), (s_right, h_right)):
        bulge = np.where(smooth, largest, 0.0) / width
        low = np.maximum(low, np.minimum(3.0 * secant, np.minimum(secant, 0.0) - bulge))
        high = np.minimum(high, np.maximum(3.0 * secant, np.maximum(secant, 0.0) + bulge))
    return low, high


def _slopes_of_runs(
    x: FloatArray, f: FloatArray, known: BoolArray, axis: int, *, periodic: bool, smooth_change: float
) -> FloatArray:
    """`limited_slopes` where some nodes have no value: every run of known nodes along the axis is a grid of its own.

    The slope is zero in a run of one node, and at the nodes without a value.
    """
    y, given = np.moveaxis(f, axis, 0).reshape(len(x), -1), np.moveaxis(known, axis, 0).reshape(len(x), -1)
    slope = np.zeros(y.shape)
    patterns, member = np.unique(given.T, axis=0, return_inverse=True)
    for i, pattern in enumerate(patterns):
        lines = np.flatnonzero(member.ravel() == i)
        if pattern.all():
            slope[:, lines] = limited_slopes(x, y[:, lines], periodic=periodic, smooth_change=smooth_change)
            continue
        order, at = np.arange(len(x)), x
        if periodic:  # begin at a node without a value, so that no run crosses the end
            first = int(np.argmin(pattern))
            order = np.r_[first : len(x) - 1, 0:first]
            at = np.where(order < first, x[order] + x[-1] - x[0], x[order])
        edges = np.flatnonzero(np.diff(np.r_[False, pattern[order], False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start > 1:
                run = order[start:stop]
                slope[np.ix_(run, lines)] = limited_slopes(at[start:stop], y[np.ix_(run, lines)], smooth_change=smooth_change)
        if periodic:
            slope[-1, lines] = slope[0, lines]
    return np.moveaxis(slope.reshape(np.moveaxis(f, axis, 0).shape), 0, axis)


def _continued(x: FloatArray, f: FloatArray, slope: FloatArray, known: BoolArray, axis: int) -> tuple[FloatArray, FloatArray]:
    """Values and slopes for the nodes without one: straight on from the nearest known node, never rising; the lower of two sides."""
    f, slope, known = np.moveaxis(f, axis, -1), np.moveaxis(slope, axis, -1), np.moveaxis(known, axis, -1)
    n = len(x)
    numbers = np.arange(n)
    before = np.maximum.accumulate(np.where(known, numbers, -1), axis=-1)
    after = np.minimum.accumulate(np.where(known, numbers, n)[..., ::-1], axis=-1)[..., ::-1]
    value, change = np.where(known, f, np.inf), np.where(known, slope, 0.0)
    for near, there in ((before, before >= 0), (after, after < n)):
        at = np.clip(near, 0, n - 1)
        own = np.take_along_axis(slope, at, -1)
        fall = own * (x - x[at])
        own_value = np.take_along_axis(f, at, -1) + np.minimum(fall, 0.0)
        lower = ~known & there & (own_value < value)
        value, change = np.where(lower, own_value, value), np.where(lower, np.where(fall < 0.0, own, 0.0), change)
    return np.moveaxis(value, -1, axis), np.moveaxis(change, -1, axis)


def _filled(
    axes: Sequence[FloatArray], f: FloatArray, slope: FloatArray, known: BoolArray, wraps: Sequence[bool]
) -> tuple[FloatArray, FloatArray]:
    """Values and slopes along the last axis at every node. A line without any value takes that of the lines beside it."""
    last = len(axes) - 1
    f, slope = _continued(axes[last], f, slope, known, last)
    for k in reversed(range(last)):
        f, _ = _continued(axes[k], f, np.zeros(f.shape), np.isfinite(f), k)
        if wraps[k]:
            ends = np.min(np.take(f, [0, -1], axis=k), axis=k, keepdims=True)
            f = np.concatenate([ends, np.take(f, np.arange(1, f.shape[k] - 1), axis=k), ends], axis=k)
    return np.where(np.isfinite(f), f, 0.0), slope


class HermiteTable:
    """Tensor-product cubic Hermite interpolation of a table with one to three axes.

    The curve and its first derivatives are continuous, and the derivatives returned are the exact ones of the curve. Each node stores
    the value and its (mixed) slopes, so a point needs the ``2^d`` nodes around it and nothing else.

    Parameters
    ----------
    axes, values
        Node positions, increasing, and the table.
    periodic
        For every axis, whether its last node repeats the first.
    smooth_change
        See `limited_slopes`.
    known
        False where the table has no value (what stands there is ignored). The slopes at a known node then come only from the known
        nodes connected to it along each axis. A node without a value gets one that continues the known ones without rising; use
        `KnownShare` to take the result to zero there.
    rises_at_start
        Along the last axis, the slope at the first node of every run of known nodes is not negative.
    """

    def __init__(
        self,
        axes: Sequence[FloatArray],
        values: FloatArray,
        *,
        periodic: Sequence[bool] = (),
        smooth_change: float = np.inf,
        known: BoolArray | None = None,
        rises_at_start: bool = False,
    ) -> None:
        self.axes = tuple(np.asarray(a, dtype=float) for a in axes)
        self.shape = values.shape
        wraps = tuple(periodic) or (False,) * len(self.axes)
        given = np.ones(values.shape, dtype=bool) if known is None else known
        partly = not given.all()

        def slopes(f: FloatArray, k: int, change: float) -> FloatArray:
            if not partly:
                return limited_slopes(self.axes[k], f, k, periodic=wraps[k], smooth_change=change)
            return _slopes_of_runs(self.axes[k], f, given, k, periodic=wraps[k], smooth_change=change)

        def everywhere(f: FloatArray, own: FloatArray, k: int) -> FloatArray:
            return own if not partly else np.where(given, own, limited_slopes(self.axes[k], f, k, periodic=wraps[k]))

        last = len(self.axes) - 1
        f = np.asarray(values, dtype=float)
        slope = slopes(f, last, smooth_change)
        if rises_at_start:
            starts = given & ~np.concatenate([np.zeros_like(given[..., :1]), given[..., :-1]], axis=-1)
            slope = np.where(starts, np.maximum(slope, 0.0), slope)
        if partly:
            f, slope = _filled(self.axes, f, slope, given, wraps)
        parts = [f, slope]
        for k in reversed(range(last)):  # last axis first: the last flag of a node then runs fastest
            parts += [everywhere(p, slopes(p, k, np.inf if i else smooth_change), k) for i, p in enumerate(parts)]
        self._table = np.stack(parts, axis=-1).reshape(-1, len(parts))
        strides = [int(np.prod(self.shape[k + 1 :])) for k in range(len(self.shape))]
        corners = np.indices((2,) * len(self.shape)).reshape(len(self.shape), -1)
        self._strides = strides
        self._corners = np.asarray(np.dot(strides, corners), dtype=np.intp)
        self._even = tuple(_even_step(a) for a in self.axes)

    def __call__(self, *points: FloatArray) -> tuple[FloatArray, ...]:
        """Value and derivative along each axis at points ``(x0, x1, ...)`` (one-dimensional arrays, inside the table).

        Below the first node of the last axis the curve goes on as a straight line.
        """
        n = len(points[0])
        out = np.empty((1 + len(self.axes), n))
        for i in range(0, n, _CHUNK):
            part = slice(i, i + _CHUNK)
            self._evaluate([p[part] for p in points], out[:, part])
        return tuple(out)

    def _evaluate(self, points: list[FloatArray], out: FloatArray) -> None:
        d, n = len(points), len(points[0])
        base = np.zeros(n, dtype=np.intp)
        weights = []
        for k, p in enumerate(points):
            cell = _cell(self.axes[k], p, self._even[k])
            base += cell * self._strides[k]
            weights.append(_weights(self.axes[k], p, cell, straight_below=k == d - 1))
        nodes = np.take(self._table, base + self._corners[:, None], axis=0)
        order = [axis for k in range(d) for axis in (k, d + 1 + k)]
        t = nodes.reshape(*(2,) * d, n, *(2,) * d).transpose(*order, d).reshape(*(4,) * d, n)
        _contract(t, weights, out)


class KnownShare:
    """A weight between 0 and 1 that is 1 at the known nodes of a grid and 0 at the others.

    Smooth steps lead from one to the other (``3 u^2 - 2 u^3`` across a cell, in every direction), so the weight has a continuous
    gradient, which is zero at every node. It is 1 in a cell whose nodes are all known.
    """

    def __init__(self, axes: Sequence[FloatArray], known: BoolArray) -> None:
        self.axes = tuple(np.asarray(a, dtype=float) for a in axes)
        self._known = np.ascontiguousarray(known, dtype=float).ravel()
        self._strides = [int(np.prod(known.shape[k + 1 :])) for k in range(known.ndim)]
        self._even = tuple(_even_step(a) for a in self.axes)

    def __call__(self, *points: FloatArray) -> tuple[FloatArray, list[FloatArray]]:
        """Weight and its derivative along each axis; points outside take the weight at the edge."""
        d = len(points)
        at, one = np.zeros(len(points[0]), dtype=np.intp), np.ones(len(points[0]))
        corners = [(at, [one] * (d + 1))]  # index of the node, its weight, and the derivatives of that weight
        for k, (axis, p) in enumerate(zip(self.axes, points, strict=True)):
            cell = _cell(axis, p, self._even[k])
            h = axis[cell + 1] - axis[cell]
            u = np.clip((p - axis[cell]) / h, 0.0, 1.0)
            up, slope = u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / h
            sides = ((cell, 1.0 - up, -slope), (cell + 1, up, slope))
            corners = [
                (at + node * self._strides[k], [w * (dw if j == k + 1 else v) for j, w in enumerate(weights)])
                for at, weights in corners
                for node, v, dw in sides
            ]
        sums = [np.asarray(sum(self._known[at] * weights[j] for at, weights in corners)) for j in range(d + 1)]
        return sums[0], sums[1:]


class LinearTable:
    """Tensor-product linear interpolation of several columns; points outside take the value at the edge."""

    def __init__(self, axes: Sequence[FloatArray], columns: FloatArray) -> None:
        self.axes = tuple(np.asarray(a, dtype=float) for a in axes)
        shape = columns.shape[:-1]
        self._table = np.ascontiguousarray(columns, dtype=float).reshape(-1, columns.shape[-1])
        self._strides = [int(np.prod(shape[k + 1 :])) for k in range(len(shape))]
        self._even = tuple(_even_step(a) for a in self.axes)

    def __call__(self, *points: FloatArray) -> FloatArray:
        """Columns at points ``(x0, x1, ...)``: shape ``(n, columns)``."""
        base = np.zeros(len(points[0]), dtype=np.intp)
        corners = [(base, np.ones(len(base)))]
        for axis, p, even, stride in zip(self.axes, points, self._even, self._strides, strict=True):
            inside = np.clip(p, axis[0], axis[-1])
            cell = _cell(axis, inside, even)
            u = (inside - axis[cell]) / (axis[cell + 1] - axis[cell])
            corners = [c for at, w in corners for c in ((at + cell * stride, w * (1.0 - u)), (at + (cell + 1) * stride, w * u))]
        return np.asarray(sum(w[:, None] * self._table[at] for at, w in corners))


def time_bracket(times_s: FloatArray, time_s: float) -> tuple[int, float]:
    """Index ``i`` and weight ``w`` so that the value at ``time_s`` is ``(1 - w) f[i] + w f[i + 1]``. ``time_s`` must be in the range."""
    i = int(np.clip(np.searchsorted(times_s, time_s, side="right") - 1, 0, len(times_s) - 2))
    return i, float((time_s - times_s[i]) / (times_s[i + 1] - times_s[i]))


def interp_in_groups(group: IntArray, x: FloatArray, f: FloatArray, group_at: IntArray, x_at: FloatArray) -> FloatArray:
    """Linear interpolation in many separate curves at once.

    Parameters
    ----------
    group, x, f
        Number of the curve, position and value of every node, one-dimensional, ordered by curve and then by increasing position.
    group_at, x_at
        Curve and position of the points wanted. The result is NaN outside the range of the curve.
    """
    low, span = float(np.min(x)), float(np.ptp(x))
    period = 2.0 * span if span > 0.0 else 1.0  # curves are laid one after the other on a single axis
    key = group * period + (x - low)
    inside = (x_at >= low) & (x_at <= low + span)
    key_at = (group_at * period + (np.where(inside, x_at, low) - low)).ravel()
    right = np.clip(np.searchsorted(key, key_at, side="left"), 1, len(key) - 1)
    left = right - 1
    wanted = group_at.ravel()
    between = (group[left] == wanted) & (group[right] == wanted) & (key[left] <= key_at) & (key_at <= key[right])
    ok = inside.ravel() & (between | (key[left] == key_at) | (key[right] == key_at))
    out = np.where(ok, np.interp(key_at, key, f), np.nan)
    return np.asarray(out.reshape(np.shape(x_at)))


def _contract(t: FloatArray, weights: list[tuple[FloatArray, FloatArray]], out: FloatArray) -> None:
    """Sum over the last axis first; ``done[0]`` is the value, the others the derivatives along the axes already summed."""
    done = [t]
    for value, slope in reversed(weights):
        done = [np.einsum("...jn,jn->...n", done[0], value), np.einsum("...jn,jn->...n", done[0], slope)] + [
            np.einsum("...jn,jn->...n", x, value) for x in done[1:]
        ]
    for k, x in enumerate(done):
        out[k] = x


def _even_step(axis: FloatArray) -> float:
    """Step of an evenly spaced axis, or 0: the cell of a point then follows from a division instead of a search."""
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    return float(step) if np.allclose(np.diff(axis), step, rtol=1e-9, atol=0.0) else 0.0


def _cell(axis: FloatArray, p: FloatArray, step: float) -> IntArray:
    if step:
        cell = ((p - axis[0]) / step).astype(np.intp)
    else:
        cell = np.searchsorted(axis, p, side="right") - 1
    return np.asarray(np.clip(cell, 0, len(axis) - 2), dtype=np.intp)


def _weights(axis: FloatArray, p: FloatArray, cell: IntArray, *, straight_below: bool) -> tuple[FloatArray, FloatArray]:
    """Cubic Hermite weights of (value, slope) at the two nodes of the cell, and their derivatives."""
    h = axis[cell + 1] - axis[cell]
    dx = p - axis[cell]
    u = dx / h
    v = 1.0 - u
    value = np.stack([(1.0 + 2.0 * u) * v * v, dx * v * v, u * u * (3.0 - 2.0 * u), -dx * u * v])
    slope = np.stack([-6.0 * u * v / h, v * (1.0 - 3.0 * u), 6.0 * u * v / h, u * (3.0 * u - 2.0)])
    if straight_below and (under := u < 0.0).any():
        value[:, under] = np.stack([np.ones_like(dx), dx, 0.0 * dx, 0.0 * dx])[:, under]
        slope[:, under] = np.array([[0.0], [1.0], [0.0], [0.0]])
    return value, slope


__all__ = ["HermiteTable", "KnownShare", "LinearTable", "interp_in_groups", "limited_slopes", "time_bracket"]
