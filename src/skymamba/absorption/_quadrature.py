# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Many integrals at once, each cut into panels that are halved until the integral stops changing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray
from ..errors import ConfigError
from ..parameters import ParameterSet

IntArray = npt.NDArray[np.int64]
Integrand = Callable[[FloatArray, IntArray], FloatArray]
"""``f(x, panel)``: x has the shape (panels, nodes), the result (panels, nodes, columns)."""

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(5)


@dataclass(frozen=True)
class Tolerance:
    """When to stop; ``defaults/absorption.toml`` explains each."""

    rel_tol: float
    abs_tol_db: float
    max_halvings: float

    @classmethod
    def read(cls, params: ParameterSet) -> Tolerance:
        """Values of the section ``[absorption]``."""
        return cls(**{f.name: positive(params, f"absorption.{f.name}") for f in fields(cls)})


def positive(params: ParameterSet, key: str) -> float:
    """Return a setting that must be a finite positive number."""
    value = params.number(key)
    if not (np.isfinite(value) and value > 0):
        raise ConfigError(f"{key} must be positive, got {value}")
    return value


def _gauss(fun: Integrand, lo: FloatArray, hi: FloatArray, panel: IntArray) -> FloatArray:
    half = 0.5 * (hi - lo)
    values = fun(0.5 * (lo + hi)[:, None] + half[:, None] * _NODES, panel)
    return np.asarray(np.einsum("pnc,n,p->pc", values, _WEIGHTS, half))


def integrate(
    fun: Integrand, lo: FloatArray, hi: FloatArray, owner: IntArray, tol: Tolerance, checked: int
) -> tuple[FloatArray, bool]:
    """Integrate over panels ``lo`` to ``hi``; panels with the same ``owner`` add up to one integral.

    A panel is halved while its five-point Gauss sum differs from that of its halves by more than its part of the tolerance of the whole
    integral, whose size is that of the first column. The first ``checked`` columns are looked at. A panel with NaN stays NaN.

    Returns the integrals over the panels given, (panels, columns), and whether all of them converged.
    """
    n_owner = int(np.max(owner)) + 1 if owner.size else 0
    panel, whole = np.arange(lo.size), _gauss(fun, lo, hi, np.arange(lo.size))
    done = np.zeros_like(whole)
    count = np.bincount(owner, minlength=n_owner)
    for _ in range(int(tol.max_halvings)):
        mid = 0.5 * (lo + hi)
        left, right = _gauss(fun, lo, mid, panel), _gauss(fun, mid, hi, panel)
        both, mine = left + right, owner[panel]
        size = np.bincount(owner, np.nan_to_num(done[:, 0]), n_owner) + np.bincount(mine, np.nan_to_num(both[:, 0]), n_owner)
        budget = (tol.rel_tol * size + tol.abs_tol_db) / np.maximum(count, 1)
        again = (np.abs(both - whole)[:, :checked] > budget[mine][:, None]).any(axis=1)
        np.add.at(done, panel[~again], both[~again])
        if not again.any():
            return done, True
        count = count + np.bincount(mine[again], minlength=n_owner)
        lo, mid, hi = lo[again], mid[again], hi[again]
        lo, hi, panel = np.concatenate([lo, mid]), np.concatenate([mid, hi]), np.tile(panel[again], 2)
        whole = np.concatenate([left[again], right[again]])
    np.add.at(done, panel, whole)
    return done, False
