# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""What the parts of the package hand to each other. Frozen after 0.1.0a1: a change here needs a decision record.

`Medium`
    the ionosphere at any point and time: every solver reads this and nothing else
`Structure`
    something that changes a medium: a travelling disturbance, a sporadic-E layer, a bubble
`RayPath`
    the result of a ray tracer
`AbsorptionResult`
    the result of an absorption calculation
`WaveField`
    a complex field on points: the handover between rays and full-wave solvers
`ThinLayer`
    where a medium or a structure changes quickly with height, so that no solver steps over it

Shapes: positions broadcast to a common shape ``S``. Vectors have shape ``S + (3,)`` in the order east, north, up at that point.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from .errors import InputError

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]


def _same_shape(owner: str, shape: tuple[int, ...], **arrays: npt.NDArray[Any] | None) -> None:
    for name, a in arrays.items():
        if a is not None and a.shape != shape:
            raise InputError(f"{owner}.{name} has shape {a.shape}, expected {shape}")


@dataclass(frozen=True)
class MediumState:
    """The ionosphere at a set of points (shape ``S``)."""

    ne_m3: FloatArray
    """Electron density, m^-3."""
    grad_ne_m3_km: FloatArray
    """Gradient of the density, m^-3 per km, ``S + (3,)`` (east, north, up)."""
    dne_dt_m3_s: FloatArray
    """Rate of change of the density at a fixed point, m^-3 per s."""
    nu_hz: FloatArray | None = None
    """Electron collision frequency for momentum transfer, s^-1. None: not known (absorption then refuses to run)."""
    b_t: FloatArray | None = None
    """Geomagnetic field, tesla, ``S + (3,)`` (east, north, up). None: not known (O and X modes then refuse to run)."""

    def __post_init__(self) -> None:
        s = self.ne_m3.shape
        _same_shape("MediumState", s, dne_dt_m3_s=self.dne_dt_m3_s, nu_hz=self.nu_hz)
        _same_shape("MediumState", (*s, 3), grad_ne_m3_km=self.grad_ne_m3_km, b_t=self.b_t)


@runtime_checkable
class Medium(Protocol):
    """An ionosphere that can be asked for its state anywhere.

    Below its lowest level a medium is free space (zero density). Outside its horizontal or upper limits it returns NaN density, and a
    solver ends the ray there with `RayStatus.LEFT_GRID`.
    """

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State at the given points, ``time_s`` seconds after the medium's reference time."""
        ...


@dataclass(frozen=True)
class ThinLayer:
    """A range of heights where the density changes over short distances: ``scale_km`` in height, ``horizontal_scale_km`` along the ground.

    A solver only sees the points it asks for, and can step over a layer that is thinner than its step. A medium or a structure prevents
    that with an optional method ``thin_layers()``, which returns a sequence of these; solvers read it through `thin_layers`. Between
    ``bottom_km`` and ``top_km`` a solver must not move by more than about half of ``scale_km`` in height without looking, and it must
    not jump across the range. Inside the range it must also not move by more than about half of ``horizontal_scale_km`` horizontally:
    a level ray meets the slope of a billow or the wall of a bubble from the side. For a tilted or patchy layer the range covers every
    height at which the layer occurs.
    """

    bottom_km: float
    top_km: float
    scale_km: float
    """Shortest vertical scale; infinite if only the horizontal one is short."""
    horizontal_scale_km: float = np.inf
    """Shortest horizontal scale; infinite for a level layer."""

    def __post_init__(self) -> None:
        if not (self.top_km > self.bottom_km and self.scale_km > 0 and self.horizontal_scale_km > 0):  # also refuses NaN
            raise InputError(f"a ThinLayer needs top_km > bottom_km and scales above 0, got {self}")


def thin_layers(source: object) -> tuple[ThinLayer, ...]:
    """Thin layers that a medium or a structure declares; none if it has no method ``thin_layers``."""
    declared = getattr(source, "thin_layers", None)
    return tuple(declared()) if declared is not None else ()


@dataclass(frozen=True)
class StructureState:
    """What a structure does to the density at a set of points: ``ne = factor * ne_background + added``."""

    factor: FloatArray
    """Multiplies the background density (1 where the structure does nothing)."""
    grad_factor_km: FloatArray
    """Gradient of the factor, per km, ``S + (3,)``."""
    dfactor_dt_s: FloatArray
    """Rate of change of the factor, per s."""
    added_ne_m3: FloatArray
    """Density added to the background, m^-3 (a sporadic-E layer exists where the background is almost empty)."""
    grad_added_m3_km: FloatArray
    """Gradient of the added density, m^-3 per km, ``S + (3,)``."""
    dadded_dt_m3_s: FloatArray
    """Rate of change of the added density, m^-3 per s."""

    def __post_init__(self) -> None:
        s = self.factor.shape
        _same_shape(
            "StructureState",
            s,
            dfactor_dt_s=self.dfactor_dt_s,
            added_ne_m3=self.added_ne_m3,
            dadded_dt_m3_s=self.dadded_dt_m3_s,
        )
        _same_shape("StructureState", (*s, 3), grad_factor_km=self.grad_factor_km, grad_added_m3_km=self.grad_added_m3_km)


@runtime_checkable
class Structure(Protocol):
    """Something that changes the density of a medium."""

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> StructureState:
        """Effect of the structure at the given points."""
        ...


class Mode(enum.StrEnum):
    """Wave mode."""

    ISOTROPIC = "isotropic"
    """The magnetic field is ignored."""
    O = "O"  # noqa: E741
    """Ordinary mode."""
    X = "X"
    """Extraordinary mode."""


class RayStatus(enum.StrEnum):
    """How a ray ended."""

    GROUND = "ground"
    """It landed."""
    TARGET_HEIGHT = "target_height"
    """It reached the height it was asked to stop at."""
    REFLECTED = "reflected"
    """Vertical sounding only: it reached its turning point and the echo is defined."""
    PENETRATED = "penetrated"
    """It left through the top of the medium."""
    LEFT_GRID = "left_grid"
    """It left through a side of the medium."""
    MAX_LENGTH = "max_length"
    """It reached the longest path allowed."""
    FAILED = "failed"
    """The solver stopped early; ``RayPath.meta["reason"]`` says why."""


@dataclass(frozen=True)
class RayPath:
    """One ray, as ``n`` points in order from the transmitter."""

    freq_hz: float
    mode: Mode
    status: RayStatus
    lat_deg: FloatArray
    lon_deg: FloatArray
    alt_km: FloatArray
    direction: FloatArray
    """Unit wave-normal direction, ``(n, 3)`` (east, north, up at each point)."""
    ray_length_km: FloatArray
    """Geometric length from the transmitter."""
    group_path_km: FloatArray
    """Speed of light times the travel time of a pulse from the transmitter."""
    phase_path_km: FloatArray
    """Phase from the transmitter, as a length in vacuum."""
    meta: Mapping[str, Any] = field(default_factory=dict)
    """Inputs and solver settings, for the record."""

    def __post_init__(self) -> None:
        s = self.lat_deg.shape
        if len(s) != 1 or s[0] < 1:
            raise InputError(f"RayPath needs one-dimensional arrays with at least one point, got shape {s}")
        _same_shape(
            "RayPath",
            s,
            lon_deg=self.lon_deg,
            alt_km=self.alt_km,
            ray_length_km=self.ray_length_km,
            group_path_km=self.group_path_km,
            phase_path_km=self.phase_path_km,
        )
        _same_shape("RayPath", (*s, 3), direction=self.direction)

    @property
    def landed(self) -> bool:
        """True when the ray reached the ground."""
        return self.status is RayStatus.GROUND


@dataclass(frozen=True)
class AbsorptionResult:
    """Absorption along one path, in positive decibels, one way."""

    total_db: float
    cumulative_db: FloatArray
    """Absorption from the start of the path to each of its points."""
    deviative_db: float
    """Part collected where the refractive index is well below 1 (see ``meta["deviative_n_max"]``)."""
    non_deviative_db: float
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WaveField:
    """A single-frequency complex field on ``n`` points of a local flat window.

    ``x_km`` is horizontal along ``azimuth_deg`` from the window's origin and ``z_km`` is height above the ground.
    A real field is ``Re(E exp(+i omega t))``.
    """

    freq_hz: float
    x_km: FloatArray
    z_km: FloatArray
    e_v_m: ComplexArray
    """Electric field, V/m, ``(n, 3)``: along x, out of the plane (y), up (z). x, y, z are right-handed, so y is 90 degrees left of x."""
    h_a_m: ComplexArray
    """Magnetic field, A/m, ``(n, 3)``, same order."""
    origin_lat_deg: float = 0.0
    origin_lon_deg: float = 0.0
    azimuth_deg: float = 0.0
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.x_km.shape
        if len(s) != 1:
            raise InputError(f"WaveField needs one-dimensional positions, got shape {s}")
        _same_shape("WaveField", s, z_km=self.z_km)
        _same_shape("WaveField", (*s, 3), e_v_m=self.e_v_m, h_a_m=self.h_a_m)


__all__ = [
    "AbsorptionResult",
    "ComplexArray",
    "FloatArray",
    "Medium",
    "MediumState",
    "Mode",
    "RayPath",
    "RayStatus",
    "Structure",
    "StructureState",
    "ThinLayer",
    "WaveField",
    "thin_layers",
]
