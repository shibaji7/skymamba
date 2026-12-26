# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Travelling ionospheric disturbances: `TravellingWave` and `ConcentricWave`.

Both multiply the density by

    1 + amplitude * envelope(height) * cos(phase),
    phase = 2 pi (s / wavelength - t / period - tan(tilt) (height - reference height) / wavelength) + phase0,

where ``s`` is a distance along the ground of the spherical Earth. The wave moves toward larger ``s`` at wavelength / period. With a
positive tilt the fronts lean forward (higher is further ahead) and the phase comes down with time, as it does for a gravity wave that
carries energy upward (Hines 1960, Can. J. Phys. 38, 1441-1481, doi:10.1139/p60-150). Gradients and rates are the exact derivatives.

The wave is a shape, not a solution of the wave equations: wavelength, period and tilt are free, and nothing links them.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ...constants import RE_KM
from ...contracts import FloatArray, StructureState, ThinLayer
from ...errors import InputError
from ...parameters import default_parameters
from ...tools.geo import east_north, unit_vector

_WIDTHS = 4.0  # where the envelope has fallen to 3e-4
_HIGHEST_KM = 2000.0  # a wave without envelope is declared up to here


@functools.lru_cache(maxsize=64)  # rays ask for the same wave thousands of times
def _circle(lat_deg: float, lon_deg: float, azimuth_deg: float) -> tuple[FloatArray, FloatArray]:
    """Unit vectors to a point and, there, along an azimuth."""
    east, north = east_north(lat_deg, lon_deg)
    azimuth = np.radians(azimuth_deg)
    start, ahead = unit_vector(lat_deg, lon_deg), np.sin(azimuth) * east + np.cos(azimuth) * north
    start.setflags(write=False)
    ahead.setflags(write=False)
    return start, ahead


@dataclass(frozen=True)
class _Wave:
    """What both waves share. Subclasses give the distance ``s`` and the size of the wave there."""

    amplitude: float
    """Largest relative change of the density, from 0 to below 1."""
    wavelength_km: float
    """Along the ground."""
    period_s: float
    lat_deg: float
    """Latitude of the origin, where ``s`` is zero."""
    lon_deg: float
    tilt_deg: float = 0.0
    """Lean of the fronts from the vertical, forward positive, between -90 and 90."""
    reference_km: float = 300.0
    """Height at which the phase does not depend on the tilt."""
    envelope_km: tuple[float, float] | None = None
    """Height and half width (standard deviation) of a Gaussian envelope; None for the same amplitude at every height."""
    phase_deg: float = 0.0
    """Phase at the origin, at the reference height, at time zero: 0 is a crest."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.amplitude < 1.0:
            raise InputError(f"amplitude must be from 0 to below 1, or the density becomes negative; got {self.amplitude}")
        if not (self.wavelength_km > 0.0 and self.period_s > 0.0):
            raise InputError(f"wavelength_km and period_s must be positive, got {self.wavelength_km} and {self.period_s}")
        if not (abs(self.lat_deg) <= 90.0 and np.isfinite(self.lon_deg)):  # noqa: PLR2004
            raise InputError(
                f"the origin must have lat_deg between -90 and 90 and a finite lon_deg; got {self.lat_deg}, {self.lon_deg}"
            )
        if not np.all(np.isfinite([self.reference_km, self.phase_deg, *(self.envelope_km or ())])):
            raise InputError("reference_km, phase_deg and envelope_km must be finite")
        if not abs(self.tilt_deg) < 90.0:  # noqa: PLR2004
            raise InputError(f"tilt_deg must be between -90 and 90, got {self.tilt_deg}")
        if self.envelope_km is not None and not self.envelope_km[1] > 0.0:
            raise InputError(f"the half width of the envelope must be positive, got {self.envelope_km[1]}")

    @property
    def speed_m_s(self) -> float:
        """Horizontal phase speed along the ground."""
        return 1.0e3 * self.wavelength_km / self.period_s

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """The heights of the wave, if its phase turns by one radian in less than ``thin_layers.below_scale_km``; otherwise none."""
        turn = np.tan(np.radians(abs(self.tilt_deg))) / self.wavelength_km  # wavelengths per km of height
        limit = default_parameters().number("thin_layers.below_scale_km")
        if self.amplitude == 0.0 or 2.0 * np.pi * turn * limit <= 1.0:
            return ()
        centre, width = self.envelope_km or (_HIGHEST_KM / 2.0, _HIGHEST_KM / 2.0 / _WIDTHS)
        return (ThinLayer(max(centre - _WIDTHS * width, 0.0), centre + _WIDTHS * width, float(1.0 / (2.0 * np.pi * turn))),)

    def _ground(self, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Distance ``s`` in km of the unit vectors ``p``, and its gradient along the ground (dimensionless vector)."""
        raise NotImplementedError

    def _size(self, s: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Relative size of the wave at ``s``, and its derivative per km."""
        return np.ones(s.shape), np.zeros(s.shape)

    def _envelope(self, alt: FloatArray) -> tuple[FloatArray, FloatArray]:
        if self.envelope_km is None:
            return np.ones(alt.shape), np.zeros(alt.shape)
        centre, width = self.envelope_km
        value = np.exp(-0.5 * ((alt - centre) / width) ** 2)
        return value, -value * (alt - centre) / width**2

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> StructureState:
        """Factor on the density at the given points; nothing is added."""
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        k, omega = 2.0 * np.pi / self.wavelength_km, 2.0 * np.pi / self.period_s
        k_up = -k * np.tan(np.radians(self.tilt_deg))
        s, direction = self._ground(unit_vector(lat, lon))
        phase = k * s + k_up * (alt - self.reference_km) - omega * time_s + np.radians(self.phase_deg)
        cos, sin = np.cos(phase), np.sin(phase)
        (size, dsize), (env, denv) = self._size(s), self._envelope(alt)
        along = self.amplitude * env * (dsize * cos - size * k * sin) * RE_KM / (RE_KM + alt)
        east, north = east_north(lat, lon)
        grad = np.stack(
            [
                along * np.sum(direction * east, axis=-1),
                along * np.sum(direction * north, axis=-1),
                self.amplitude * size * (denv * cos - env * k_up * sin),
            ],
            axis=-1,
        )
        zero = np.zeros(alt.shape)
        return StructureState(
            factor=1.0 + self.amplitude * size * env * cos,
            grad_factor_km=grad,
            dfactor_dt_s=np.asarray(self.amplitude * size * env * omega * sin),
            added_ne_m3=zero,
            grad_added_m3_km=np.zeros((*alt.shape, 3)),
            dadded_dt_m3_s=zero.copy(),
        )


@dataclass(frozen=True)
class TravellingWave(_Wave):
    """A wave with straight fronts that travels in one direction.

    ``s`` is the distance along the great circle that leaves the origin at ``azimuth_deg``, and the fronts cross that circle at right
    angles. On a sphere such fronts converge to the side: at a distance ``d`` from the circle the wavelength is shorter by the factor
    ``cos(d / Earth radius)`` (1.5 % at 1100 km), so put the origin near the region of interest. They meet a quarter of the globe away.
    """

    azimuth_deg: float = 0.0
    """Direction of travel at the origin, clockwise from north."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if not np.isfinite(self.azimuth_deg):
            raise InputError(f"azimuth_deg must be finite, got {self.azimuth_deg}")

    def _ground(self, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        start, ahead = _circle(self.lat_deg, self.lon_deg, self.azimuth_deg)
        x, y = p @ start, p @ ahead
        return np.asarray(RE_KM * np.arctan2(y, x)), (x[..., None] * ahead - y[..., None] * start) / (x**2 + y**2)[..., None]


@dataclass(frozen=True)
class ConcentricWave(_Wave):
    """Rings that spread from the origin, for example above a thunderstorm or an earthquake.

    ``s`` is the distance from the origin. The size of the wave is ``x^2 / (1 + x^2)^(5/4)`` with ``x = s / wavelength``, scaled to a
    largest value of 1 (at two wavelengths): it falls as the square root of the distance, as for rings that keep their energy, and is
    zero at the centre, where a direction of travel has no meaning. The rings are there at all times: the start of the source is not
    modelled.
    """

    def _ground(self, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        centre = unit_vector(self.lat_deg, self.lon_deg)
        cos = p @ centre
        outward = cos[..., None] * p - centre
        sin = np.linalg.norm(outward, axis=-1)
        return np.asarray(RE_KM * np.arctan2(sin, cos)), outward / np.maximum(sin, 1.0e-15)[..., None]

    def _size(self, s: FloatArray) -> tuple[FloatArray, FloatArray]:
        x = s / self.wavelength_km
        largest = 4.0 / 5.0**1.25
        value = x**2 / (1.0 + x**2) ** 1.25 / largest
        slope = x * (2.0 - 0.5 * x**2) / (1.0 + x**2) ** 2.25 / largest / self.wavelength_km
        return value, slope


__all__ = ["ConcentricWave", "TravellingWave"]
