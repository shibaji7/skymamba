# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""One-dimensional shapes with their derivatives."""

from __future__ import annotations

import numpy as np

from ...contracts import FloatArray

SECH2_FWHM = 2.0 * float(np.arccosh(np.sqrt(2.0)))
"""Full width at half maximum of ``sech^2(u)``."""
RAMP_STEEPNESS = 1.875
"""Largest slope of `ramp`, times the length of the ramp."""
_FAR = 300.0


def ramp(x: FloatArray, length: float) -> tuple[FloatArray, FloatArray]:
    """Zero up to 0, one from ``length`` on, and ``10 t^3 - 15 t^4 + 6 t^5`` between. Returns value and slope.

    The value, the slope and the curvature are continuous.
    """
    t = np.clip(x / length, 0.0, 1.0)
    value = np.minimum(t * t * t * (10.0 + t * (6.0 * t - 15.0)), 1.0)  # rounding must not pass 1: a density could be negative
    return value, 30.0 * (t * (1.0 - t)) ** 2 / length


def window(x: FloatArray, width: float, edge: float) -> tuple[FloatArray, FloatArray]:
    """One inside, zero outside, exactly one half at ``x = +-width/2``; the ramps have length ``edge`` (at most ``width``).

    Returns value and slope.
    """
    value, slope = ramp(0.5 * (width + edge) - np.abs(x), edge)
    return value, -np.sign(x) * slope


def sech2(z: FloatArray, below: float, above: float) -> tuple[FloatArray, FloatArray]:
    """``sech^2(z / scale)`` with one scale below zero and one above, and its derivative."""
    rate = np.where(z < 0.0, 1.0 / below, 1.0 / above)
    e = np.exp(-2.0 * np.minimum(np.abs(z) * rate, _FAR))
    value = 4.0 * e / (1.0 + e) ** 2
    return value, -2.0 * rate * np.sign(z) * value * (1.0 - e) / (1.0 + e)
