# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Density on a vertical plane through a medium, on the grid of the phase screens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import RE_KM
from ..contracts import FloatArray, Medium
from ..errors import GridError, InputError
from ..tools.geo import destination

_MIN_POINTS = 16
_POINTS_AT_ONCE = 500_000


@dataclass(frozen=True)
class DensityCut:
    """Electron density on a grid of a vertical plane."""

    x_km: FloatArray
    """``n`` equally spaced horizontal positions."""
    z_km: FloatArray
    """``m`` increasing heights."""
    ne_m3: FloatArray
    """Density, ``(m, n)``."""
    inner_km: float | None = None
    """Smallest inner scale of the irregularities in it, for the checks of the sampling; None: not known, not checked."""
    outer_km: float | None = None
    """Largest outer scale, for the check of the width."""

    def __post_init__(self) -> None:
        for name, v in (("x_km", self.x_km), ("z_km", self.z_km)):
            if v.ndim != 1 or v.size < 2 or not (np.isfinite(v).all() and (np.diff(v) > 0).all()):  # noqa: PLR2004
                raise GridError(f"DensityCut.{name} must be one-dimensional and increasing, with at least two points")
        if self.ne_m3.shape != (self.z_km.size, self.x_km.size):
            raise InputError(f"DensityCut.ne_m3 has shape {self.ne_m3.shape}, expected {(self.z_km.size, self.x_km.size)}")
        if not np.isfinite(self.ne_m3).all() or (self.ne_m3 < 0).any():
            raise InputError("DensityCut.ne_m3 must be finite and not negative; NaN means that the plane leaves the medium")


@dataclass(frozen=True)
class VerticalPlane:
    """A window in a vertical plane.

    The window is flat and the Earth in it is round: x is level at the middle, z is the height there, and the height of a point is
    ``sqrt((Re + z)^2 + x^2) - Re``. This is the geometry of a plane wave that comes down vertically at the middle.
    """

    lat_deg: float
    """Latitude of the middle."""
    lon_deg: float
    azimuth_deg: float
    """Direction of positive x, clockwise from north."""
    width_km: float
    """Whole width. A part on each side is lost, see `skymamba.scintillation.propagation.GroundField`."""
    bottom_km: float
    """Lowest height of the irregularities; below it the wave travels in free space."""
    top_km: float
    """Highest height; free space above it."""
    dx_km: float
    """Horizontal spacing. A quarter of the inner scale of the irregularities, and of ``sqrt(wavelength * distance)``, or less."""
    dz_km: float
    """Largest spacing of the heights, one screen between each two. Half of the inner scale or less."""

    def __post_init__(self) -> None:
        if not np.isfinite([self.lat_deg, self.lon_deg, self.azimuth_deg]).all() or not abs(self.lat_deg) <= 90:  # noqa: PLR2004
            raise InputError("the place and the azimuth of a VerticalPlane must be finite, with a latitude from -90 to 90")
        if not (0 <= self.bottom_km < self.top_km < np.inf and self.dz_km > 0 and self.dx_km > 0):
            raise GridError("a VerticalPlane needs 0 <= bottom_km < top_km, and dx_km and dz_km above 0")
        if not _MIN_POINTS * self.dx_km <= self.width_km < RE_KM:
            raise GridError(f"width_km must be at least {_MIN_POINTS} times dx_km, and below the radius of the Earth")

    @property
    def x_km(self) -> FloatArray:
        """Horizontal positions, 0 in the middle."""
        n = round(self.width_km / self.dx_km)
        return np.asarray((np.arange(n) - 0.5 * (n - 1)) * self.dx_km)

    @property
    def z_km(self) -> FloatArray:
        """Heights, with a spacing of ``dz_km`` or a little less."""
        return np.linspace(self.bottom_km, self.top_km, int(np.ceil((self.top_km - self.bottom_km) / self.dz_km - 1e-9)) + 1)

    def sample(self, medium: Medium, time_s: float = 0.0) -> DensityCut:
        """Density of a medium on the plane.

        The scales of the irregularities are read from the attribute ``spectrum`` of the structures of a
        `skymamba.ionosphere.analytic.PerturbedMedium`. For another medium they are not known, and the sampling is not checked against them.
        """
        x, z = self.x_km, self.z_km
        ne = np.empty((z.size, x.size))
        rows = max(1, _POINTS_AT_ONCE // x.size)  # a medium also returns gradients: this limits the memory
        for first in range(0, z.size, rows):
            part = slice(first, first + rows)
            up = RE_KM + z[part, None]
            lat, lon = destination(self.lat_deg, self.lon_deg, self.azimuth_deg, RE_KM * np.arctan(x / up))
            ne[part] = medium.state(lat, lon, np.hypot(up, x) - RE_KM, time_s).ne_m3
        inner, outer = _scales(medium)
        return DensityCut(x, z, ne, min(inner, default=None), max(outer, default=None))


def _scales(medium: object) -> tuple[list[float], list[float]]:
    """Inner and outer scales, km, of the irregularities in a medium and in its background."""
    inner: list[float] = []
    outer: list[float] = []
    while medium is not None:
        for structure in getattr(medium, "structures", ()):
            spectrum = getattr(structure, "spectrum", None)
            if spectrum is not None:
                inner.append(float(spectrum.inner_km))
                outer.append(float(spectrum.outer_km))
        medium = getattr(medium, "background", None)
    return inner, outer


__all__ = ["DensityCut", "VerticalPlane"]
