# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Refractive index when the collision frequency of an electron grows with its energy (Sen and Wyller 1960).

In air an electron of energy u kT collides at the rate nu_m u, with nu_m the mono-energetic collision frequency at the most probable speed
sqrt(2kT/m) (Phelps and Pack 1959; Sen and Wyller 1960, J. Geophys. Res. 65, 3931). For a Maxwellian the plasma then responds as cold plasma
does, with 1/(1 +- Y - iZ) in each component of the dielectric tensor replaced by its mean over the energies:

.. math::
    a(q) = \frac{1}{\Gamma(5/2)} \int_0^\infty \frac{u^{3/2} e^{-u}}{q - i Z_m u}\, du
         = \frac{y}{Z_m}\, C_{3/2}(y) + \frac{5 i}{2 Z_m}\, C_{5/2}(y), \qquad y = q / Z_m,\ Z_m = \nu_m/\omega

with q = 1 + Y, 1 - Y for the two components that rotate about the field and q = 1 along it. The index follows from the same quadratic
equation in n^2 as for cold plasma, so every angle and both modes are consistent. a(q) is evaluated in closed form through the scaled
complementary error function of a complex argument, or for abs(q) > 4 Z_m by Gauss-Laguerre quadrature.

The modes are labelled as in `skymamba.physics.appleton_hartree`: O is 1 - X a(1) at 90 degrees and 1 - X a(1 + Y) along the field, and a
label follows one wave continuously as X grows. Where the coupling points are differs from cold plasma, here for Y = 0.3:

- the one near X = 1 moves up as nu_m grows: to X = 1.02 for Z_m = 0.1, 1.17 for 0.3 and 2.05 for 1;
- from about Z_m = 0.3 there is a second one at large X and close to 90 degrees: X = 61 for 0.3 and 13.6 for 1;
- for Z_m = 3 and more there is none, and the labels never change places.

Each point acts as in cold plasma: at an X beyond it, the labels change places at its critical angle. For X < 1 they never do.

For nu_m much smaller than abs(omega +- omega_B) the result is Appleton-Hartree with nu = 5/2 nu_m, and for nu_m much larger with 3/2 nu_m.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, roots_genlaguerre

from ..contracts import ComplexArray, FloatArray, Mode
from ..errors import InputError
from . import appleton_hartree as _cold
from ._ratios import Ratios, divide, from_plasma, group_from_square, index_from_square, magnetoionic

_FAR = 4.0  # abs(q)/z above which the mean is a sum over nodes; the closed form loses digits as the cube of it
_NODES, _WEIGHTS = roots_genlaguerre(40, 1.5)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()
_WEAK_Y = 0.01  # below it the differences between components come from a Taylor series in Y
_WEAK_TERMS = 8
_ORDERS = (1.5, 2.5)


def _near(y: FloatArray) -> tuple[ComplexArray, ComplexArray]:
    """G(y) = mean of 1/(u + iy) and its derivative: G = 4/3 (1/2 - s + sqrt(pi) s^(3/2) erfcx(sqrt(s))) with s = iy."""
    s = 1j * y
    a = np.sqrt(s)
    e = np.sqrt(np.pi) * erfcx(a)
    return 4.0 / 3.0 * (0.5 - s + s * a * e), 4j / 3.0 * (-1.0 - s + a * (1.5 + s) * e)


def _far(q: FloatArray, z: FloatArray, count: int) -> list[ComplexArray]:
    """Means of (q - i z u)^-k for k = 1 to ``count``, by Gauss-Laguerre quadrature with the weight u^(3/2) e^-u."""
    out = [np.zeros(q.shape, dtype=complex) for _ in range(count)]
    for node, weight in zip(_NODES, _WEIGHTS, strict=True):
        inverse = 1.0 / (q - 1j * z * node)
        term = weight * inverse
        for total in out:
            total += term
            term = term * inverse
    return out


def _mean_response(q: npt.ArrayLike, z: npt.ArrayLike) -> tuple[ComplexArray, ComplexArray]:
    """a(q), the mean of 1/(q - i z u) over the energies, and da/dq."""
    q, z = np.broadcast_arrays(np.asarray(q, dtype=float), z)
    far = np.abs(q) >= _FAR * z
    with np.errstate(all="ignore"):
        g, dg = _near(np.where(far, 1.0, q / z))
        a, b = _far(np.where(far, q, 1.0), np.where(far, z, 0.0), 2)
        return np.where(far, a, 1j * g / z), np.where(far, -b, 1j * dg / z**2)


def _taylor(z: FloatArray) -> list[ComplexArray]:
    """Taylor coefficients of a(q) about q = 1, orders 0 to 7.

    With s = i/z the function obeys s G' = (3/2 + s) G - 1, which gives the higher orders from the first two.
    """
    far = _FAR * z <= 1.0
    powers = _far(np.ones_like(z), np.where(far, z, 0.0), _WEAK_TERMS)
    s = 1j / z
    near = list(_mean_response(1.0, z))
    for k in range(1, _WEAK_TERMS - 1):
        near.append(((1.5 + s - k) * near[k] + s * near[k - 1]) / (k + 1))
    return [np.where(far, (-1) ** k * powers[k], near[k]) for k in range(_WEAK_TERMS)]


def collision_integral(order: float, y: npt.ArrayLike) -> FloatArray:
    r"""Integral C_p(y) of Sen and Wyller for p = 3/2 or 5/2, to about 13 digits.

    .. math:: C_p(y) = \frac{1}{\Gamma(p + 1)} \int_0^\infty \frac{x^p e^{-x}}{x^2 + y^2}\, dx

    Parameters
    ----------
    order : float
        p, 1.5 or 2.5.
    y : array_like
        Ratio such as (omega +- omega_B)/nu_m; C_p is even in it.
    """
    if order not in _ORDERS:
        raise InputError(f"order must be 1.5 or 2.5, got {order}")
    y = np.abs(np.asarray(y, dtype=float))
    a, _ = _mean_response(y, 1.0)
    if order == _ORDERS[1]:
        return np.asarray(0.4 * a.imag)
    with np.errstate(all="ignore"):
        return np.where(y == 0, 4.0 / 3.0, a.real / y)


class _Terms(NamedTuple):
    """The coefficients that decide between the modes: (B^2 - 4AC)/X^2 = u^2 + v^2 = w^2, with slopes f d/df."""

    s: ComplexArray
    par: ComplexArray
    product: ComplexArray
    u: ComplexArray
    v: ComplexArray
    w: ComplexArray
    ds: ComplexArray
    dpar: ComplexArray
    dproduct: ComplexArray
    dw: ComplexArray


def _responses(r: Ratios) -> tuple[ComplexArray, ...]:
    """s, a(1), d, e, product, b and their slopes.

    s and d are half the sum and difference of a(1-Y) and a(1+Y), e = s - a(1), product = a(1+Y) a(1-Y) and b = product - a(1) s.

    omega a depends on omega +- omega_B only, so f da/df = a + da/dq. In a weak field d is of order Y and e of order Y^2, so they come
    from the series in Y and not from differences. Elsewhere product and b must not come from s and d: near the gyrofrequency a(1-Y) is so
    much larger than a(1+Y) that s^2 - d^2 has no correct digit.
    """
    (plus, dplus), (minus, dminus), (par, dpar) = (_mean_response(q, r.z) for q in (1.0 + r.y, 1.0 - r.y, 1.0))
    s, ds = 0.5 * (plus + minus), 0.5 * (dplus + dminus)
    d, dd, e, de = 0.5 * (minus - plus), 0.5 * (dminus - dplus), s - par, ds - dpar
    product, dproduct = plus * minus, dplus * minus + plus * dminus
    b, db = product - par * s, dproduct - dpar * s - par * ds
    weak = r.y < _WEAK_Y
    if weak.any():
        t, y, y2 = _taylor(r.z), r.y, r.y**2
        d = np.where(weak, -y * (t[1] + y2 * (t[3] + y2 * t[5])), d)
        dd = np.where(weak, -2.0 * y * (t[2] + y2 * (2.0 * t[4] + y2 * 3.0 * t[6])), dd)
        e = np.where(weak, y2 * (t[2] + y2 * (t[4] + y2 * t[6])), e)
        de = np.where(weak, y2 * (3.0 * t[3] + y2 * (5.0 * t[5] + y2 * 7.0 * t[7])), de)
        b = np.where(weak, s * e - d * d, b)
        db = np.where(weak, ds * e + s * de - 2.0 * d * dd, db)
    return s, par, d, e, product, b, s + ds, par + dpar, d + dd, e + de, 2.0 * product + dproduct, 2.0 * b + db


def _terms(r: Ratios) -> _Terms:
    s, par, d, e, product, b, ds, dpar, dd, de, dproduct, db = _responses(r)
    x, c, p = r.x, np.abs(r.cos), r.sin2
    u, v = p * (e - x * b), 2.0 * c * d * (1.0 - x * par)
    # w^2 = (u + iv)(u - iv), each factor linear in x: the principal roots of the factors relative to x = 0 are continuous in x
    f1, f2 = p * e + 2j * c * d, p * e - 2j * c * d
    w0 = np.sqrt(f1) * np.sqrt(f2)
    w0 = np.where((w0 * np.conj(p * e + 2.0 * c * d)).real < 0, -w0, w0)
    w = w0 * np.sqrt((u + 1j * v) / f1) * np.sqrt((u - 1j * v) / f2)
    du = p * (de + 2.0 * x * b - x * db)
    dv = 2.0 * c * (dd * (1.0 - x * par) + d * (2.0 * x * par - x * dpar))
    return _Terms(s, par, product, u, v, w, ds, dpar, dproduct, (u * du + v * dv) / w)


def _general(r: Ratios, sign: float) -> tuple[ComplexArray, ComplexArray]:
    """Solve A n^4 - B n^2 + C = 0 by the formula that has no cancellation, with the slope."""
    t, x, p, c2 = _terms(r), r.x, r.sin2, r.cos**2
    perp, along, rl = 1.0 - x * t.s, 1.0 - x * t.par, 1.0 - 2.0 * x * t.s + x * x * t.product
    dperp, dalong = x * (2.0 * t.s - t.ds), x * (2.0 * t.par - t.dpar)
    drl = x * (4.0 * t.s - 2.0 * t.ds) + x * x * (t.dproduct - 4.0 * t.product)
    a, da = perp * p + along * c2, dperp * p + dalong * c2
    b, db = rl * p + along * perp * (1.0 + c2), drl * p + (dalong * perp + along * dperp) * (1.0 + c2)
    c, dc = along * rl, dalong * rl + along * drl
    root, droot = sign * x * t.w, sign * x * (t.dw - 2.0 * t.w)
    direct = np.abs(b + root) >= np.abs(b - root)
    top, dtop = np.where(direct, b + root, 2.0 * c), np.where(direct, db + droot, 2.0 * dc)
    bottom, dbottom = np.where(direct, 2.0 * a, b - root), np.where(direct, 2.0 * da, db - droot)
    n2 = divide(top, bottom)
    return n2, (dtop - n2 * dbottom) / bottom


def _solve(mode: Mode, r: Ratios) -> tuple[ComplexArray, ComplexArray]:
    """n^2 and f d(n^2)/df."""
    mode = Mode(mode)
    with np.errstate(all="ignore"):
        par, dpar = _mean_response(1.0, r.z)
        n2, slope = 1.0 - r.x * par, r.x * (par - dpar)
        if mode is not Mode.ISOTROPIC:
            pair = _general(r, 1.0 if mode is Mode.O else -1.0)
            n2, slope = np.where(r.no_field, n2, pair[0]), np.where(r.no_field, slope, pair[1])
    empty, calm = (r.x == 0) | r.stopped, r.z == 0
    n2, slope = np.where(empty, 1.0, n2), np.where(empty, 0.0, slope)
    if calm.any():
        cold = _cold._solve(mode, r)
        n2, slope = np.where(calm, cold[0], n2), np.where(calm, cold[1], slope)
    return n2, slope


def refractive_index_squared(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_m_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Square of the refractive index.

    Parameters
    ----------
    freq_hz : array_like
        Wave frequency, Hz.
    ne_m3 : array_like
        Electron density, m^-3.
    mode : Mode
        O, X, or ISOTROPIC to ignore the field. With ``b_t = 0`` all three are the same.
    nu_m_hz : array_like
        Mono-energetic collision frequency of Sen and Wyller, s^-1. It is **not** the momentum-transfer frequency of `MediumState.nu_hz`:
        see `skymamba.physics.collision`.
    b_t : array_like
        Strength of the magnetic field, tesla.
    theta_deg : array_like
        Angle between the wave normal and the field, 0 to 180 degrees.

    Returns
    -------
    numpy.ndarray
        Complex n^2 with Im(n^2) <= 0, in the broadcast shape of the inputs; 1 for infinite ``nu_m_hz``.
    """
    return _solve(mode, from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_m_hz=nu_m_hz))[0]


def refractive_index(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_m_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Complex refractive index n with Im(n) <= 0 (parameters as in `refractive_index_squared`)."""
    return index_from_square(refractive_index_squared(freq_hz, ne_m3, mode=mode, nu_m_hz=nu_m_hz, b_t=b_t, theta_deg=theta_deg))


def group_index(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_m_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Group index n + f dn/df at fixed density, field, nu_m and angle, from the exact derivative (parameters as above)."""
    return group_from_square(*_solve(mode, from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_m_hz=nu_m_hz)))


def polarisation(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    *,
    mode: Mode,
    nu_m_hz: npt.ArrayLike = 0.0,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> ComplexArray:
    """Wave polarisation E2/E1, with the axes and signs of `skymamba.physics.appleton_hartree.polarisation`."""
    mode = magnetoionic(mode)
    r = from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_m_hz=nu_m_hz)
    cold = _cold.polarisation(freq_hz, ne_m3, mode=mode, b_t=b_t, theta_deg=theta_deg)
    with np.errstate(all="ignore"):
        t = _terms(r)
        ratio = np.where(r.cos == 0, 0.0, np.sign(r.cos) * t.v / (t.u + t.w))
    warm = 1j * ratio if mode is Mode.O else divide(-1j, ratio)
    stopped = _cold.polarisation(freq_hz, ne_m3, mode=mode, nu_hz=np.inf, b_t=b_t, theta_deg=theta_deg)
    return np.where((r.z == 0) | r.no_field, cold, np.where(r.stopped, stopped, warm))


__all__ = ["collision_integral", "group_index", "polarisation", "refractive_index", "refractive_index_squared"]
