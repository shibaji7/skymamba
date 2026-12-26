# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""The turning point of a wave with collisions: the loss beyond the real reflection height, and the leak of the O wave into the Z mode.

**Beyond the real height.** Without collisions n^2 is zero at the real height h1. With them it is zero at a complex height hc,
and the loss of a reflected wave is that of the phase integral from the ground to hc (Budden 1985, The Propagation of Radio
Waves, phase integral method): the integral over real heights up to h1, plus

.. math:: B = 8.686\, \frac{\omega}{c}\, \Bigl| \mathrm{Im} \int_{h_1}^{h_c} n\, dh \Bigr| .

n^2 is known at real heights only. It is continued to complex ones by a polynomial through 13 samples about h1, over a range as
wide as the distance to hc. The same with 7 of them tells how good it is. For n^2 linear in height B is 2/3 n^3/(dn^2/dh) at h1.

**The leak of the O wave.** Where the field is steep, O and the wave called Z above X = 1 are equal at two complex heights near
X = 1, a distance Zc L above and below it, with Zc = Y sin^2(theta) / (2 abs(cos(theta))) and L the scale of the density there.
The O wave then passes in part into the Z mode. The phase integral between the two points gives the part of the amplitude that O
loses at one reflection,

.. math:: T = \exp\Bigl(-k L Z_c \Bigl|\int_{-1}^{1} (n_O - n_X)\, dv\Bigr|\Bigr), \qquad X = 1 + i Z_c v ,

so that the echo keeps 1 - T of its amplitude. This was derived here and compared with coupled full-wave solutions with no way
back for the Z wave: 1 - (1 - T)^2 agrees within 2e-3 for T from 0.006 to 0.91 (``tests/physics/test_absorption_turning.py``). T
does not depend on nu to first order. The Z wave is reflected at X = 1 + Y, and up to T of the amplitude comes back into the
echo with a phase that the O ray does not know. So the echo is weaker than the O ray says by something between 0 and about
-20 log10(1 - 2 T) dB. In 50 full-wave solutions for Chapman layers it was never more than 1 % above this.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..contracts import ComplexArray, FloatArray

_NODES = np.cos(np.pi * np.arange(12, -1, -1) / 12.0)  # Chebyshev points: every second one is the set of 7
_TO_POWERS = np.linalg.inv(np.vander(_NODES, increasing=True))
_TO_POWERS_COARSE = np.linalg.inv(np.vander(_NODES[::2], increasing=True))
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(32)
_GAUSS_X, _GAUSS_W = 0.5 * (_GAUSS_X + 1.0), 0.5 * _GAUSS_W
_SHORTEST_KM = 1e-3  # sampling range where collisions are so few that hc is even closer
_DIFFERENCE_KM = 1e-2  # step of the first guess of hc
_NEWTON = 30


def _value(powers: ComplexArray, z: ComplexArray) -> tuple[ComplexArray, ComplexArray]:
    """Polynomials (columns, powers) and their derivatives at points (columns, any)."""
    p, d = np.zeros_like(z), np.zeros_like(z)
    for k in range(powers.shape[1] - 1, -1, -1):
        d = d * z + p
        p = p * z + powers[:, k, None]
    return p, d


def _to_the_zero(powers: ComplexArray, guess: ComplexArray, start: FloatArray) -> ComplexArray:
    """Integral of the root of a polynomial from the real point ``start`` to its zero near ``guess``."""
    zero = guess[:, None]
    for _ in range(_NEWTON):
        p, d = _value(powers, zero)
        zero = zero - p / np.where(d == 0, 1.0, d)
    span = start[:, None] - zero
    # z = zero + span t^2: the polynomial is t^2 times something that has no zero, and the root of that is smooth
    ratio = _value(powers, zero + span * _GAUSS_X**2)[0] / _GAUSS_X**2
    n = np.sqrt(ratio)
    at_start = np.sqrt(_value(powers, start[:, None].astype(complex))[0])
    at_start = np.abs(at_start.real) - 1j * np.abs(at_start.imag)
    n = np.where((n * np.conj(at_start)).real < 0, -n, n)
    return np.asarray(-(n * 2.0 * _GAUSS_X**2 * _GAUSS_W).sum(axis=1) * span[:, 0])


def beyond_reflection(
    index_squared: Callable[[FloatArray], ComplexArray], height_km: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Minus the imaginary part of the integral of n from the real reflection height to the complex zero, and its error, km.

    ``index_squared`` gives n^2 at heights (columns, points). NaN if the continuation finds no zero.
    """
    h = _DIFFERENCE_KM
    below, here, above = index_squared(height_km[:, None] + np.array([-h, 0.0, h])).T
    above = np.where(np.isfinite(above), above, 2.0 * here - below)  # the medium ends here
    slope, bend = (above - below) / (2.0 * h), (above - 2.0 * here + below) / h**2
    root = np.sqrt(slope**2 - 2.0 * here * bend)
    root = np.where((root * np.conj(slope)).real < 0, -root, root)
    with np.errstate(divide="ignore", invalid="ignore"):
        guess = np.where(here == 0, 0.0, -2.0 * here / (slope + root))
        half = np.maximum(np.abs(guess), _SHORTEST_KM)
        samples = index_squared(height_km[:, None] + half[:, None] * _NODES)
        one_sided = ~np.isfinite(samples).all(axis=1)
        if one_sided.any():  # stay below the end of the medium
            shifted = index_squared(height_km[:, None] + half[:, None] * (_NODES - 1.0))
            samples = np.where(one_sided[:, None], shifted, samples)
        start = one_sided.astype(float)
        fine, coarse = (
            half * -_to_the_zero(s @ to.T, guess / half + start, start).imag
            for s, to in ((samples, _TO_POWERS), (samples[:, ::2], _TO_POWERS_COARSE))
        )
    return np.asarray(fine), np.abs(fine - coarse)


def window_transmission(y: FloatArray, theta_deg: FloatArray, scale_phase: FloatArray) -> FloatArray:
    """Part T of the amplitude that the O wave loses to the Z mode at X = 1.

    ``y`` is fB/f, ``theta_deg`` the angle between the field and the density gradient, along which the wave travels, and
    ``scale_phase`` omega/c times the scale L = 1/(dX/dh) at X = 1. Exactly along the field T is 1: the O wave does not turn at
    X = 1 at all.
    """
    theta = np.radians(theta_deg)
    c, half = np.abs(np.cos(theta))[..., None], (0.5 * y * np.sin(theta) ** 2)[..., None]
    v = np.sin(0.5 * np.pi * _GAUSS_X**2)  # the index behaves as sqrt(v) at one end and has a branch point at the other
    root = np.cos(0.5 * np.pi * _GAUSS_X**2)
    weight = _GAUSS_W * np.pi * _GAUSS_X * root
    with np.errstate(divide="ignore", invalid="ignore"):
        w = -1j * half / c * v
        # n^2 = W (1 + g)/(1 + W g), g = Y cos^2/(h (1 +- sqrt(1 - v^2))), multiplied through by h (1 +- sqrt(1 - v^2))
        m = (half * (1.0 + root), half * v**2 / (1.0 + root))
        q = y[..., None] * c**2
        n_o, n_x = (np.sqrt(w * (k + q) / (k + w * q)) for k in m)
        exponent = scale_phase * (half / c)[..., 0] * 2.0 * np.abs(((n_o - n_x).real * weight).sum(axis=-1))
    return np.asarray(
        np.where((half[..., 0] == 0) & (y > 0), 1.0, np.where(y == 0, 0.0, np.exp(-np.nan_to_num(exponent, nan=np.inf))))
    )


def oblique_leak(y: FloatArray, normal: FloatArray, momentum: FloatArray, scale_phase: float) -> float:
    r"""Part of the amplitude that an O ray in any direction loses to the Z mode at X = 1, there and back.

    Near X = 1 the two waves meet where the wave normal is along the field with the index ``Nc = sqrt(Y / (1 + Y))``. The dispersion
    equation is there of second order in the index and the height, and the power that goes through is exact for it (the method of
    Mjolhus 1990, Radio Science 25, for a gradient at any angle beta to the field):

    .. math:: P = \exp\Bigl(-\pi k L \sqrt{\frac{Y}{2D}} \Bigl[m_\perp^2 + \frac{2 (1 + Y)}{D} m_\parallel^2\Bigr]\Bigr), \qquad
              D = \sin^2\beta + 2 (1 + Y) \cos^2\beta ,

    with m the part across the gradient of the index vector minus Nc along the field: in the plane of field and gradient, and across it.
    The ray passes one such place for each sense of the field, and keeps ``(1 - P1) (1 - P2)`` of its power.

    Against oblique full waves at 3 MHz the power kept agrees within 0.01 for a scale of 5 km and Y = 0.47, and within 0.02 for Y = 0.2.

    ``y`` is the vector of length fB/f along the field, ``normal`` the unit vector along the density gradient, ``momentum`` the index
    times the wave normal at the top of the ray, and ``scale_phase`` omega/c times the scale of the density at X = 1.
    """
    size = float(np.linalg.norm(y))
    if size == 0:
        return 0.0
    along = y / size
    cos = float(along @ normal)
    aside = np.cross(along, normal)
    sin = float(np.linalg.norm(aside))
    d = sin**2 + 2.0 * (1.0 + size) * cos**2
    level = momentum - (momentum @ normal) * normal
    kept = 1.0
    for sense in (1.0, -1.0):
        miss = level - sense * np.sqrt(size / (1.0 + size)) * (along - cos * normal)
        across = float(miss @ aside) / sin if sin > 0 else 0.0
        within = float(miss @ miss) - across**2
        kept *= -np.expm1(-np.pi * scale_phase * np.sqrt(0.5 * size / d) * (across**2 + 2.0 * (1.0 + size) / d * within))
    return float(1.0 - np.sqrt(kept))


def largest_leak_db(transmission: float) -> float:
    """How much weaker than the O ray the echo can be, for a leak T into the Z mode: the part T comes back in antiphase."""
    return float(-20.0 * np.log10(max(1.0 - 2.0 * transmission, np.finfo(float).tiny)))
