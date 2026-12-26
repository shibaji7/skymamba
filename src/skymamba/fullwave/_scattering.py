# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Scattering matrices of thin layers and their combination.

A transfer matrix through an evanescent layer holds the growing and the decaying wave together and loses the small one to rounding. A
scattering matrix holds only the bounded ratios out/in, so layers may be joined through any thickness (Redheffer's star product; Li 1996,
J. Opt. Soc. Am. A 13, 1024, compares the forms; both from memory).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..contracts import ComplexArray

MAX_NORM = 1.0
"""Largest norm of a step matrix: the series below then stops at 1/19! = 1e-17, and no wave grows by more than e in one step."""
_TERMS = 18


class Scattering(NamedTuple):
    """Waves out of a layer for waves in: arrays ``(n, m, m)``, ``m`` polarisations."""

    r: ComplexArray
    """Reflection of a wave from below."""
    t: ComplexArray
    """Transmission upwards."""
    r_top: ComplexArray
    """Reflection of a wave from above."""
    t_down: ComplexArray
    """Transmission downwards."""

    def take(self, index: slice | np.ndarray) -> Scattering:
        """Select layers."""
        return Scattering(*(a[index] for a in self))


def exponential(a: ComplexArray) -> ComplexArray:
    """Matrix exponential by its power series, for norms up to `MAX_NORM`."""
    one = np.eye(a.shape[-1])
    out = one + a / _TERMS
    for k in range(_TERMS - 1, 0, -1):
        out = one + a @ out / k
    return np.asarray(out)


def from_transfer(p: ComplexArray) -> Scattering:
    """Scattering matrix of layers whose matrix ``p`` takes the waves (up, down) from the bottom to the top."""
    m = p.shape[-1] // 2
    t_down = np.linalg.inv(p[..., m:, m:])
    r_top = p[..., :m, m:] @ t_down
    r = -t_down @ p[..., m:, :m]
    return Scattering(r, p[..., :m, :m] + p[..., :m, m:] @ r, r_top, t_down)


def join(low: Scattering, high: Scattering) -> Scattering:
    """Two layers, one above the other, as one."""
    one = np.eye(low.r.shape[-1])
    up = np.linalg.inv(one - low.r_top @ high.r) @ low.t
    down = np.linalg.inv(one - high.r @ low.r_top) @ high.t_down
    return Scattering(low.r + low.t_down @ high.r @ up, high.t @ up, high.r_top + high.t @ low.r_top @ down, low.t_down @ down)


def join_all(s: Scattering) -> Scattering:
    """Join all layers, in pairs, so that rounding errors grow with the logarithm of their number."""
    while (n := s.r.shape[0]) > 1:
        even = n - n % 2
        pairs = join(s.take(slice(0, even, 2)), s.take(slice(1, even, 2)))
        s = pairs if n == even else Scattering(*(np.concatenate([a, b[-1:]]) for a, b in zip(pairs, s, strict=True)))
    return s


def running_join(s: Scattering) -> Scattering:
    """Layers 0 to j joined, for every j (parallel prefix scan)."""
    n = s.r.shape[0]
    if n == 1:
        return s
    even = n - n % 2
    odd = running_join(join(s.take(slice(0, even, 2)), s.take(slice(1, even, 2))))
    count = (n - 1) // 2
    rest = join(odd.take(slice(0, count)), s.take(slice(2, None, 2)))
    out = [a.copy() for a in s]
    for a, o, e in zip(out, odd, rest, strict=True):
        a[1::2], a[2::2] = o, e
    return Scattering(*out)


def upside_down(s: Scattering) -> Scattering:
    """Order and direction reversed, so that `running_join` works from the top."""
    return Scattering(s.r_top[::-1], s.t_down[::-1], s.r[::-1], s.t[::-1])
