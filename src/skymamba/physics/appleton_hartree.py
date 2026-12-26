# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Refractive index of a cold magnetised plasma with collisions (Appleton-Hartree equation).

With X = (fp/f)^2, Y = fB/f, Z = nu/omega, U = 1 - iZ, W = U - X and theta the angle between wave normal and field, for exp(+i omega t):

.. math::
    n^2 = 1 - \frac{X W}{U W - \tfrac12 Y^2 \sin^2\theta \pm S}, \qquad
    S = \sqrt{\tfrac14 Y^4 \sin^4\theta + Y^2 \cos^2\theta\, W^2}

(Ratcliffe 1959, The Magneto-Ionic Theory; Budden 1985, The Propagation of Radio Waves, ch. 4). The code uses algebraically equal forms
without cancellation, so n^2 keeps its relative accuracy up to the reflection point.

**What the labels O and X mean**

- For X < 1, O is the upper sign: n^2 = 1 - X/U at 90 degrees, where the field does not matter, and 1 - X/(U + Y) along the field.
  Between them it changes continuously with the angle. X is the other wave.
- For larger X a label follows the same wave continuously in X, at fixed Y, Z and theta. This is what a wave does in a layer.
- The two waves are equal at the coupling point X = 1, Z = Zc, with Zc = Y sin^2(theta) / (2 abs(cos(theta))). This is the critical
  collision frequency nu_c = omega_B sin^2(theta) / (2 abs(cos(theta))). So beyond X = 1 the labels depend on the side of Zc:

  - Z < Zc (quasi-transverse, usual in the E and F regions): without collisions O is reflected at X = 1, and X at X = 1 - Y (for Y < 1).
    Above X = 1 the X label is the Z mode, which is reflected at X = 1 + Y.
  - Z >= Zc (quasi-longitudinal): O passes X = 1 and goes on, close to n^2 = 1 - X/(U + Y abs(cos(theta))). The nearer to the field, the
    better this approximation. Exactly along the field it is exact, and Zc = 0, so O passes X = 1 without collisions too.

  At a fixed X > 1 the labels therefore change places at the angle where Zc = Z. For X < 1 they never do.

Without a field (``b_t = 0``) O and X are both the isotropic wave and return the same index.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..contracts import ComplexArray, Mode
from ._ratios import Ratios, divide, from_plasma, group_from_square, index_from_square, magnetoionic


class _Terms(NamedTuple):
    """Quantities of the general solution, and their slopes f d/df at fixed density, field and collision frequency."""

    u: ComplexArray
    w: ComplexArray
    m: ComplexArray  # (Y sin^2/2 + S/Y)
    du: ComplexArray
    dw: ComplexArray
    dm: ComplexArray


def _root(r: Ratios) -> ComplexArray:
    """S/Y, followed continuously in X from X = 0: S^2/Y^2 = (|cos| W + ih)(|cos| W - ih) with h = Y sin^2/2.

    Each factor is turned by 90 degrees into the right half plane, where the principal root is continuous.
    """
    c, h = np.abs(r.cos), 0.5 * r.y * r.sin2
    gap = c * r.z - h
    passes = gap >= 0  # Z >= Zc
    along = c * (1.0 - r.x)
    first = np.sqrt(c * r.z + h + 1j * along)
    second = np.sqrt(np.abs(gap) + 1j * np.where(passes, along, -along))
    return np.asarray(first * second * np.where(passes, -1j, 1.0), dtype=np.complex128)


def _terms(r: Ratios) -> _Terms:
    u = 1.0 - 1j * r.z
    w = (1.0 - r.x) - 1j * r.z
    du = np.asarray(1j * r.z, dtype=np.complex128)
    dw = np.asarray(du + 2.0 * r.x, dtype=np.complex128)
    h, s = 0.5 * r.y * r.sin2, _root(r)
    ds = (r.cos**2 * w * dw - h * h) / s
    return _Terms(u, w, h + s, du, dw, ds - h)


def _resonance(r: Ratios, t: _Terms) -> tuple[ComplexArray, ComplexArray]:
    """W (U^2 - Y^2) - X Y^2 sin^2, which is zero where a mode resonates, and its slope."""
    long, xy = (t.u - r.y) * (t.u + r.y), r.x * r.y**2 * r.sin2
    return t.w * long - xy, t.dw * long + 2.0 * t.w * (t.u * t.du + r.y**2) + 4.0 * xy


def _ordinary(r: Ratios, t: _Terms) -> tuple[ComplexArray, ComplexArray]:
    """n^2 = W (1 + g)/(U + W g) with g = Y cos^2/m, and its slope."""
    g = np.where(r.cos == 0, 0.0, r.y * r.cos**2 / t.m)
    dg = -g * (1.0 + np.where(r.cos == 0, 0.0, t.dm / t.m))
    top, dtop = t.w * (1.0 + g), t.dw * (1.0 + g) + t.w * dg
    bottom, dbottom = t.u + t.w * g, t.du + t.dw * g + t.w * dg
    # Near its resonance (X > 1, Y about 1) the bottom cancels. Its product with U W - Y m does not.
    other = t.u * t.w - r.y * t.m
    exact, _ = _resonance(r, t)
    bottom = np.where(np.abs(bottom) < 0.5 * np.abs(t.u), exact / other, bottom)
    n2 = divide(top, bottom)
    return n2, (dtop - n2 * dbottom) / bottom


def _extraordinary(r: Ratios, t: _Terms) -> tuple[ComplexArray, ComplexArray]:
    """n^2 = (W^2 - Y^2)(m U + q W)/((m + q)(W (U^2 - Y^2) - X Y^2 sin^2)) with q = Y cos^2, and its slope."""
    y2, q = r.y**2, r.y * r.cos**2
    a, da = (t.w - r.y) * (t.w + r.y), 2.0 * t.w * t.dw + 2.0 * y2
    b, db = t.m * t.u + q * t.w, t.dm * t.u + t.m * t.du - q * t.w + q * t.dw
    c, dc = t.m + q, t.dm - q
    d, dd = _resonance(r, t)
    n2 = divide(a * b, c * d)
    return n2, ((da * b + a * db) - n2 * (dc * d + c * dd)) / (c * d)


def _longitudinal(r: Ratios, sign: float) -> tuple[ComplexArray, ComplexArray]:
    """n^2 = 1 - X/(U + sign Y) and its slope: along the field, and without a field."""
    y, u = sign * r.y, 1.0 - 1j * r.z
    bottom = u + y
    n2 = divide(bottom - r.x, bottom)
    return n2, np.asarray(r.x / bottom * (2.0 + (1j * r.z - y) / bottom), dtype=np.complex128)


def _solve(mode: Mode, r: Ratios) -> tuple[ComplexArray, ComplexArray]:
    """n^2 and f d(n^2)/df."""
    mode = Mode(mode)
    with np.errstate(all="ignore"):
        n2, slope = _longitudinal(r, 0.0)
        if mode is not Mode.ISOTROPIC:
            sign, general = (1.0, _ordinary) if mode is Mode.O else (-1.0, _extraordinary)
            for where, pair in ((~r.no_field, _longitudinal(r, sign)), ((r.sin2 != 0) & ~r.no_field, general(r, _terms(r)))):
                n2, slope = np.where(where, pair[0], n2), np.where(where, pair[1], slope)
    empty = (r.x == 0) | r.stopped
    return np.where(empty, 1.0, n2), np.where(empty, 0.0, slope)


def _squared(mode: Mode, r: Ratios) -> ComplexArray:
    return _solve(mode, r)[0]


def _group(mode: Mode, r: Ratios) -> ComplexArray:
    return group_from_square(*_solve(mode, r))


def refractive_index_squared(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Square of the refractive index. Its real part keeps its sign beyond a reflection, which ray equations need.

    Parameters
    ----------
    freq_hz : array_like
        Wave frequency, Hz.
    ne_m3 : array_like
        Electron density, m^-3.
    mode : Mode
        O or X (defined at the top of this module), or ISOTROPIC to ignore the field. With ``b_t = 0`` all three are the same.
    nu_hz : array_like
        Effective electron collision frequency, s^-1 (see `skymamba.physics.collision` for its relation to the Sen-Wyller one).
    b_t : array_like
        Strength of the magnetic field, tesla.
    theta_deg : array_like
        Angle between the wave normal and the field, 0 to 180 degrees.

    Returns
    -------
    numpy.ndarray
        Complex n^2 with Im(n^2) <= 0, in the broadcast shape of the inputs; +inf exactly at a resonance (it is real and changes
        sign there), and 1 for infinite ``nu_hz``.
    """
    return _squared(mode, from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_hz=nu_hz))


def refractive_index(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Complex refractive index n with Im(n) <= 0 (parameters as in `refractive_index_squared`)."""
    return index_from_square(refractive_index_squared(freq_hz, ne_m3, mode=mode, nu_hz=nu_hz, b_t=b_t, theta_deg=theta_deg))


def group_index(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Group index n + f dn/df at fixed density, field, collision frequency and angle, from the exact derivative.

    The delay of a pulse uses the real part. It grows as 1/n towards reflection and is infinite there. Parameters as in
    `refractive_index_squared`. X = (fp/f)^2 is rounded to 16 digits, which limits the relative accuracy to about 1e-16/(1 - X).
    """
    return _group(mode, from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_hz=nu_hz))


def polarisation(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Wave polarisation rho = E2/E1 of the electric field across the wave normal k.

    Axis 1 lies in the plane of k and the field B, on the side of increasing angle from B, so that E1 is (cos(theta), 0, -sin(theta)) in
    axes with B along the third and k = (sin(theta), 0, cos(theta)). Axis 2 is along B x k. Axes 1, 2 and k are right-handed.

    With exp(+i omega t), rho = -i is a field that turns from axis 1 to axis 2. Along B (theta = 0) that is the sense in which electrons
    turn, and it is the X mode; O has rho = +i. Both change sign at 180 degrees. At 90 degrees O has rho = 0 (E along B) and X has infinite
    rho. The product of the two is always 1. Parameters as in `refractive_index_squared`; ISOTROPIC is refused. For zero field the result is
    the limit of a weak field.
    """
    mode = magnetoionic(mode)
    r = from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_hz=nu_hz)
    with np.errstate(all="ignore"):
        t = _terms(r)
        ratio = np.where(r.cos == 0, 0.0, np.where((r.sin2 == 0) | r.no_field | r.stopped, np.sign(r.cos), r.cos * t.w / t.m))
    return 1j * ratio if mode is Mode.O else divide(-1j, ratio)


__all__ = ["group_index", "polarisation", "refractive_index", "refractive_index_squared"]
