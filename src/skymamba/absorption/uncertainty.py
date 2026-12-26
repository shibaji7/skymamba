# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""How much an absorption result moves when its inputs do.

The calculation is repeated with one input changed at a time. There is no sampling. For a few independent inputs with small effects, the
root of the sum of the squares is the combined spread; for large ones look at the single results.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, MediumState, ThinLayer, thin_layers
from ..errors import InputError, MissingInputError
from ..parameters import ParameterSet, default_parameters

DENSITY, COLLISIONS = "density", "collisions"
_OWN_SECTIONS = ("absorption", "vertical_absorption", "ray_absorption", "turning_point", "highest_affected_frequency")


@dataclass(frozen=True)
class ScaledMedium:
    """A medium with its density and collision frequency multiplied by constants."""

    background: Medium
    density_factor: float = 1.0
    collision_factor: float = 1.0
    """Multiplies the whole of ``nu_hz``. A change of density does not change ``nu_hz``, although its part with ions would follow it."""

    def __post_init__(self) -> None:
        for name in ("density_factor", "collision_factor"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise InputError(f"{name} must not be negative, got {value}")

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State of the background, scaled."""
        s, k = self.background.state(lat_deg, lon_deg, alt_km, time_s), self.density_factor
        if s.nu_hz is None and self.collision_factor != 1.0:
            raise MissingInputError("the medium has no collision frequencies to scale (nu_hz)")
        nu = None if s.nu_hz is None else self.collision_factor * s.nu_hz
        return replace(s, ne_m3=k * s.ne_m3, grad_ne_m3_km=k * s.grad_ne_m3_km, dne_dt_m3_s=k * s.dne_dt_m3_s, nu_hz=nu)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Those of the background."""
        return thin_layers(self.background)


@dataclass(frozen=True)
class Spread:
    """Result of `absorption_spread`; every array has the shape of what ``calculate`` returns, after the axis of the factors."""

    base_db: FloatArray
    """With nothing changed."""
    changed_db: Mapping[str, FloatArray]
    """For each input, the results with its factors, in the order given."""
    low_db: FloatArray
    """Smallest of all results."""
    high_db: FloatArray
    """Largest of all results."""
    combined_db: FloatArray
    """Root of the sum over the inputs of the square of the largest change each of them makes."""


def absorption_spread(
    calculate: Callable[[Medium, ParameterSet], npt.ArrayLike],
    medium: Medium | Callable[[ParameterSet], Medium],
    factors: Mapping[str, Sequence[float]],
    *,
    params: ParameterSet | None = None,
) -> Spread:
    """Repeat a calculation with one input at a time multiplied by each of its factors.

    Parameters
    ----------
    calculate
        ``f(medium, params)`` that returns decibels: a number or an array of fixed shape.
    medium
        The ionosphere, or a function that makes it from a `ParameterSet`. The function is needed to vary the coefficients of
        ``[collision]``, because they act when the collision frequencies are made. With a finished medium they would have no effect, which
        is refused.
    factors
        For each input the factors to try, for example ``{"density": (0.8, 1.2), "collision.nu_en_n2_a": (0.9, 1.1)}``.
        ``density`` and ``collisions`` scale the medium; any other name is a parameter, ``section.name``.
    params
        Starting parameters (None: the shipped ones).
    """
    p = params or default_parameters()
    finished = isinstance(medium, Medium)
    if not factors or any(len(v) == 0 for v in factors.values()):
        raise InputError("factors must name at least one input, and give each at least one factor")
    for name in factors.keys() - {DENSITY, COLLISIONS}:
        p.number(name)
        if finished and name.partition(".")[0] not in _OWN_SECTIONS:
            raise InputError(f"{name} acts when the medium is made: give a function that makes the medium from a ParameterSet")

    def run(name: str | None = None, factor: float = 1.0) -> FloatArray:
        own = p if name in (None, DENSITY, COLLISIONS) else p.with_overrides({str(name): factor * p.number(str(name))})
        made = medium if isinstance(medium, Medium) else medium(own)
        if name in (DENSITY, COLLISIONS):
            made = ScaledMedium(made, factor if name == DENSITY else 1.0, factor if name == COLLISIONS else 1.0)
        return np.asarray(calculate(made, own), dtype=float)

    base = run()
    changed = {name: np.stack([run(name, float(k)) for k in tries]) for name, tries in factors.items()}
    every = np.concatenate([base[None], *changed.values()])
    combined = np.sqrt(sum((np.abs(v - base).max(axis=0) ** 2 for v in changed.values()), np.zeros(base.shape)))
    return Spread(base, changed, every.min(axis=0), every.max(axis=0), combined)


__all__ = ["ScaledMedium", "Spread", "absorption_spread"]
