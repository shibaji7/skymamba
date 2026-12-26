# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Ionospheres given by a formula, and the combination of a medium with structures.

They have exact derivatives and, for several of them, exact answers to compare a solver with (``tests/physics/closed_forms.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, MediumState, Structure, ThinLayer, thin_layers
from ..errors import InputError


@dataclass(frozen=True, kw_only=True)
class LayeredMedium:
    """Base of the media whose density depends on height only, with a constant collision rate and magnetic field.

    Subclasses implement `profile`. All values are given by name: ``ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0)``.
    """

    nu_hz: float | None = None
    """Collision frequency, s^-1, the same everywhere; None if not wanted."""
    b_enu_t: tuple[float, float, float] | None = None
    """Magnetic field (east, north, up), tesla, the same everywhere; None if not wanted."""
    top_km: float = 1000.0
    """Above this height the state is NaN: the medium ends."""

    def profile(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Density (m^-3) and its derivative with height (m^-3 per km)."""
        raise NotImplementedError

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Heights that a solver must not step over; none for a medium without a layer."""
        return ()

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State at the given points (the same at every latitude, longitude and time)."""
        del time_s
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        del lat, lon
        ne, dne = self.profile(alt)
        ne = np.where(alt > self.top_km, np.nan, ne)
        grad = np.zeros((*alt.shape, 3))
        grad[..., 2] = np.where(alt > self.top_km, np.nan, dne)
        nu = None if self.nu_hz is None else np.full(alt.shape, float(self.nu_hz))
        b = None if self.b_enu_t is None else np.broadcast_to(np.asarray(self.b_enu_t, dtype=float), (*alt.shape, 3)).copy()
        return MediumState(ne_m3=ne, grad_ne_m3_km=grad, dne_dt_m3_s=np.zeros(alt.shape), nu_hz=nu, b_t=b)


@dataclass(frozen=True, kw_only=True)
class UniformMedium(LayeredMedium):
    """The same density everywhere (zero gives free space)."""

    ne_m3: float = 0.0

    def profile(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Constant density."""
        return np.full(alt_km.shape, float(self.ne_m3)), np.zeros(alt_km.shape)


@dataclass(frozen=True, kw_only=True)
class ParabolicLayer(LayeredMedium):
    """``ne = peak (1 - ((h - peak height) / half thickness)^2)``, zero outside: virtual heights are known exactly."""

    peak_ne_m3: float = 1.0e12
    peak_km: float = 300.0
    half_thickness_km: float = 100.0

    def profile(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Parabola inside the layer, zero outside."""
        u = (alt_km - self.peak_km) / self.half_thickness_km
        inside = np.abs(u) < 1.0
        ne = np.where(inside, self.peak_ne_m3 * (1.0 - u**2), 0.0)
        return ne, np.where(inside, -2.0 * self.peak_ne_m3 * u / self.half_thickness_km, 0.0)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """The whole layer."""
        return (ThinLayer(self.peak_km - self.half_thickness_km, self.peak_km + self.half_thickness_km, self.half_thickness_km),)


@dataclass(frozen=True, kw_only=True)
class ChapmanLayer(LayeredMedium):
    """Chapman layer ``ne = peak exp(c (1 - z - exp(-z)))``, ``z = (h - peak height) / scale height``.

    ``c`` is 0.5 for recombination proportional to the square of the density (alpha layer) and 1 for the beta layer.
    """

    peak_ne_m3: float = 1.0e12
    peak_km: float = 300.0
    scale_km: float = 50.0
    c: float = 0.5

    def profile(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Chapman function."""
        z = (alt_km - self.peak_km) / self.scale_km
        e = np.exp(-np.maximum(z, -500.0))
        ne = self.peak_ne_m3 * np.exp(self.c * (1.0 - z - e))
        return ne, ne * self.c * np.where(ne > 0.0, e - 1.0, 0.0) / self.scale_km

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """The part with more than about 1 % of the peak density."""
        return (ThinLayer(self.peak_km - 3.0 * self.scale_km, self.peak_km + 10.0 * self.scale_km, self.scale_km),)


@dataclass(frozen=True, kw_only=True)
class EpsteinLayer(LayeredMedium):
    """Symmetric Epstein layer ``ne = peak sech^2((h - peak height) / scale)``: reflection and transmission are known exactly."""

    peak_ne_m3: float = 1.0e11
    peak_km: float = 105.0
    scale_km: float = 1.0

    def profile(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Squared hyperbolic secant."""
        u = np.clip((alt_km - self.peak_km) / self.scale_km, -300.0, 300.0)
        ne = self.peak_ne_m3 / np.cosh(u) ** 2
        return ne, -2.0 * ne * np.tanh(u) / self.scale_km

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """The part with more than about 1 % of the peak density."""
        return (ThinLayer(self.peak_km - 3.0 * self.scale_km, self.peak_km + 3.0 * self.scale_km, self.scale_km),)


class PerturbedMedium:
    """A medium changed by structures, applied in the order given: ``ne = factor * ne + added`` for each of them."""

    def __init__(self, background: Medium, structures: Sequence[Structure]) -> None:
        if not isinstance(background, Medium):
            raise InputError(f"background must be a Medium, got {type(background).__name__}")
        self.background = background
        self.structures = tuple(structures)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Those of the background and of every structure."""
        return tuple(layer for part in (self.background, *self.structures) for layer in thin_layers(part))

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State with every structure applied; gradients and rates follow from the product rule."""
        m = self.background.state(lat_deg, lon_deg, alt_km, time_s)
        ne, grad, rate = m.ne_m3, m.grad_ne_m3_km, m.dne_dt_m3_s
        for structure in self.structures:
            s = structure.state(lat_deg, lon_deg, alt_km, time_s)
            grad = s.factor[..., None] * grad + ne[..., None] * s.grad_factor_km + s.grad_added_m3_km
            rate = s.factor * rate + ne * s.dfactor_dt_s + s.dadded_dt_m3_s
            ne = s.factor * ne + s.added_ne_m3
        return MediumState(ne_m3=ne, grad_ne_m3_km=grad, dne_dt_m3_s=rate, nu_hz=m.nu_hz, b_t=m.b_t)


__all__ = ["ChapmanLayer", "EpsteinLayer", "LayeredMedium", "ParabolicLayer", "PerturbedMedium", "UniformMedium"]
