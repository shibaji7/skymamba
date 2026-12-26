# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Checked inputs of the refractive-index formulas as the dimensionless ratios X, Y, Z."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import cosdg, sindg

from ..contracts import ComplexArray, FloatArray, Mode
from ..errors import InputError
from ..units import gyrofrequency_hz, plasma_frequency_hz

HALF_TURN_DEG = 180.0
# Beyond these the effect on the index is far below rounding, and the general formulas would under- or overflow
_NO_FIELD_Y = 1e-60
_STOPPED_Z = 1e100
_RESONANT_N = 1e50  # an index above this is reported as an infinite group index


@dataclass(frozen=True)
class Ratios:
    """X = (fp/f)^2, Y = fB/f, Z = nu/omega and the angle, broadcast to one shape."""

    x: FloatArray
    y: FloatArray
    z: FloatArray
    cos: FloatArray
    sin2: FloatArray

    @property
    def no_field(self) -> npt.NDArray[np.bool_]:
        """Where the field is zero, or too weak to matter."""
        return np.asarray(self.y < _NO_FIELD_Y)

    @property
    def stopped(self) -> npt.NDArray[np.bool_]:
        """Where collisions are so frequent (infinite included) that the electrons do not move: the index is 1."""
        return np.asarray(self.z > _STOPPED_Z)


def non_negative(**arrays: npt.ArrayLike) -> list[FloatArray]:
    """Return the arguments as float arrays; raise if any is negative (NaN passes: it marks points outside a medium)."""
    out = []
    for name, a in arrays.items():
        v = np.asarray(a, dtype=float)
        if (v < 0).any():
            raise InputError(f"{name} must not be negative")
        out.append(v)
    return out


def frequency(freq_hz: npt.ArrayLike) -> FloatArray:
    """Return the frequency as a float array; raise unless it is positive."""
    f = np.asarray(freq_hz, dtype=float)
    if (f <= 0).any():
        raise InputError("freq_hz must be positive")
    return f


def from_xyz(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike, theta_deg: npt.ArrayLike) -> Ratios:
    """Broadcast the ratios. Sine and cosine are exact at 0, 90 and 180 degrees."""
    theta = np.asarray(theta_deg, dtype=float)
    if ((theta < 0) | (theta > HALF_TURN_DEG)).any():
        raise InputError("theta_deg must be between 0 and 180")
    x, y, z, c, s2 = np.broadcast_arrays(np.asarray(x, dtype=float), y, z, cosdg(theta), sindg(theta) ** 2)
    return Ratios(x, y, z, c, s2)


def from_plasma(
    freq_hz: npt.ArrayLike, ne_m3: npt.ArrayLike, b_t: npt.ArrayLike, theta_deg: npt.ArrayLike, **nu: npt.ArrayLike
) -> Ratios:
    """Ratios of a plasma; ``nu`` is the one collision frequency, given under the name to use in messages."""
    f = frequency(freq_hz)
    ne, b, rate = non_negative(ne_m3=ne_m3, b_t=b_t, **nu)
    return from_xyz((plasma_frequency_hz(ne) / f) ** 2, gyrofrequency_hz(b) / f, rate / (2.0 * np.pi * f), theta_deg)


def divide(top: Any, bottom: Any) -> ComplexArray:
    """Complex quotient that is +inf where only the bottom is zero (numpy gives NaN there)."""
    with np.errstate(all="ignore"):
        q = np.asarray(top / bottom, dtype=complex)
    return np.where((bottom == 0) & (top != 0), complex(np.inf), q)


def index_from_square(n2: ComplexArray) -> ComplexArray:
    """Root of n^2 with Re(n) >= 0 and Im(n) <= 0: the wave decays along its phase propagation, for exp(+i omega t)."""
    n = np.sqrt(n2)
    out = np.empty_like(n)
    out.real, out.imag = np.abs(n.real), -np.abs(n.imag)
    return out


def group_from_square(n2: ComplexArray, slope: ComplexArray) -> ComplexArray:
    """Group index n + f dn/df from n^2 and its slope f d(n^2)/df; infinite where n = 0 and at a resonance."""
    n = index_from_square(n2)
    with np.errstate(all="ignore"):
        return np.where(np.abs(n) > _RESONANT_N, complex(np.inf), divide(n2 + 0.5 * slope, n))


def magnetoionic(mode: Mode) -> Mode:
    """Return the mode; raise for ISOTROPIC, which has no polarisation of its own."""
    if Mode(mode) is Mode.ISOTROPIC:
        raise InputError("mode must be O or X: without a field any polarisation propagates")
    return Mode(mode)
