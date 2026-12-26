# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Steps of the ray tracers: one step of the integrator, its length, and the heights passed in it.

The layout of the state is free: any array whose shape broadcasts with the step lengths given (rays by columns or by rows).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, ThinLayer
from ..ionosphere.structures.sporadic_e import SlopingLayer

BoolArray = npt.NDArray[np.bool_]
Rhs = Callable[[FloatArray], FloatArray]
Motion = tuple[FloatArray, FloatArray]
"""Height, km, and its rate of change with the group path."""
Place = Callable[[], tuple[FloatArray, FloatArray, float]]
"""Latitude and longitude of the rays, degrees, and the time, s."""

# Dormand and Prince (1980), RK5(4)7M: nodes are not needed (the medium is frozen); the last row of _A is the fifth-order solution
_A = (
    np.array([1 / 5]),
    np.array([3 / 40, 9 / 40]),
    np.array([44 / 45, -56 / 15, 32 / 9]),
    np.array([19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729]),
    np.array([9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]),
    np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]),
)
_E = np.array([71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40])  # fifth minus fourth order
_ORDER = 5
_SAFETY, _SHRINK, _GROW = 0.9, 0.2, 5.0  # usual step control (Hairer, Norsett and Wanner 1993, Solving ODEs I, section II.4)
_HALVE = 0.5  # where the trial step left the medium and there is no error estimate


def _sum(weights: FloatArray, stages: FloatArray) -> FloatArray:
    """Weighted sum of the stages. ``einsum`` and not ``tensordot``: the threads of the latter double the time of a search for rays."""
    return np.asarray(np.einsum("i,i...->...", weights, stages))


def dormand_prince(rhs: Rhs, y: FloatArray, k1: FloatArray, h: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One 5(4) step of Dormand and Prince (1980, J. Comput. Appl. Math. 6, 19).

    ``k1`` is the derivative at ``y`` and ``h`` broadcasts with ``y``. Returns the new state, its derivative (``k1`` of the next step) and
    the error estimate.
    """
    k = np.empty((len(_A) + 1, *y.shape))
    k[0] = k1
    new = y
    for i, a in enumerate(_A, start=1):
        new = y + h * _sum(a, k[:i])
        k[i] = rhs(new)
    return new, k[-1], h * _sum(_E, k)


def step_factor(size: FloatArray) -> FloatArray:
    """Factor for the next step from the error of this one in units of the tolerance; NaN (left the medium) halves it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.clip(_SAFETY * size ** (-1.0 / _ORDER), _SHRINK, _GROW)
    return np.where(np.isfinite(size), factor, _HALVE)


class LayerSteps:
    """How far a step may go without missing a layer.

    A step changes the height by at most ``max_height_km``. For each layer that the medium declares (`skymamba.contracts.ThinLayer`):

    - the height changes by at most the distance to the layer plus ``fraction`` of its vertical scale (or of its thickness, if that is
      less), so that no step crosses an edge without ending just inside;
    - inside, the ray moves along the ground by at most ``fraction`` of the horizontal scale, and a step that enters does not go
      further than that after the edge.

    The distance to the layer counts upwards and downwards, because a ray can turn within a step. The smallest limit of all layers
    holds, so they may overlap.

    A tilted layer (`skymamba.ionosphere.structures.sporadic_e.SlopingLayer`) counts with its heights above the ray, if `longest` is told
    where the ray is, and otherwise with the heights that it has anywhere.
    """

    def __init__(self, layers: Sequence[ThinLayer], fraction: float, max_height_km: float) -> None:
        self.max_height_km = max_height_km
        limits = [(v, fraction * min(v.scale_km, v.top_km - v.bottom_km), fraction * v.horizontal_scale_km) for v in layers]
        self.layers = [v for v in limits if v[1] < max_height_km or np.isfinite(v[2])]  # the others limit nothing

    def longest(self, motion: Motion, bend_km: FloatArray, level: FloatArray, place: Place | None = None) -> FloatArray:
        """Longest step (group path) that keeps to the limits.

        ``bend_km`` is the second derivative of the height with the group path, 1/km, and ``level`` the horizontal part of the momentum,
        ``n cos(elevation)``. A change of height ``d`` takes at least the ``h`` that solves ``|climb| h + |bend| h^2 / 2 = d``: a level ray
        gets a long step, and one that turns is not judged by its climb alone. ``place`` is asked for latitude and longitude (degrees)
        and the time (s) if a layer is tilted; the layer then comes nearer by its slope times ``level`` too.
        """
        alt, speed = motion[0], np.abs(motion[1])

        def rise(d: FloatArray | float, speed: FloatArray = speed) -> FloatArray:
            with np.errstate(divide="ignore", invalid="ignore"):
                h = 2.0 * d / (speed + np.sqrt(speed**2 + 2.0 * np.abs(bend_km) * d))
            return np.where(np.asarray(d) > 0, h, 0.0)

        out = rise(self.max_height_km)
        for layer, inside, side in self.layers:
            bottom: FloatArray | float = layer.bottom_km
            top: FloatArray | float = layer.top_km
            closing = speed
            if place is not None and isinstance(layer, SlopingLayer):
                bottom, top, slope = layer.above(*place())
                closing = speed + slope * level
            away = np.maximum(np.maximum(bottom - alt, alt - top), 0.0)
            out = np.minimum(out, rise(away + inside, closing))
            if np.isfinite(side):
                with np.errstate(divide="ignore"):
                    out = np.minimum(out, rise(away, closing) + side / level)
        return out

    @property
    def any_declared(self) -> bool:
        """Whether a declared layer limits the steps; if not, `longest` needs neither ``bend_km`` nor ``level`` (give zeros)."""
        return bool(self.layers)


def turning_height(start: Motion, end: Motion, h: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Where a ray turns inside a step, as a fraction of it, and the height there, from the cubic through both ends.

    NaN for a ray that does not turn (its climb keeps its sign).
    """
    s, extreme = np.full(h.shape, np.nan), np.full(h.shape, np.nan)
    turn = np.flatnonzero(start[1] * end[1] < 0)
    if turn.size:
        a, v0, v1, d = start[0][turn], (start[1] * h)[turn], (end[1] * h)[turn], (end[0] - start[0])[turn]
        c2, c3 = 3 * d - 2 * v0 - v1, v0 + v1 - 2 * d  # height = a + v0 s + c2 s^2 + c3 s^3
        # root of v0 + 2 c2 s + 3 c3 s^2 between 0 and 1, in the form that does not cancel
        root = np.clip(-v0 / (c2 + np.copysign(np.sqrt(np.maximum(c2**2 - 3 * c3 * v0, 0.0)), -v0)), 0.0, 1.0)
        s[turn], extreme[turn] = root, a + root * (v0 + root * (c2 + root * c3))
    return s, extreme


def first_passage(start: Motion, end: Motion, h: FloatArray, above: BoolArray, level_km: float) -> FloatArray:
    """Length of step within which the height ``level_km`` is first passed, NaN if it is not (``above``: the side at the start).

    A ray that turns inside the step can pass the level twice and end on the side where it began, so the turning height counts too.
    """
    s, extreme = turning_height(start, end, h)
    twice = np.isfinite(s) & ((extreme >= level_km) != above)
    return np.where((end[0] >= level_km) != above, h, np.where(twice, s * h, np.nan))
