# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""O and X rays that come down on a great circle, although the magnetic field pushes them off it.

A ray of `skymamba.raytrace.ray2d` stays in its plane. An O or X ray does not, and neither does any real ray in an ionosphere with a
gradient across the path. So the launch direction is tilted sideways until the ray lands on the great circle. With the tilt b, the
elevation e of a fan is the angle in the plane: the direction is ``cos b (cos e, sin e)`` in the plane and ``sin b`` to the right of it.
That works at the zenith too, where turning the azimuth does nothing.

A mirror moves the landing point sideways by the group path times b, less on a round Earth. That is the first correction, and secant steps
follow. The tilt changes smoothly along a branch, so each new ray starts with that of its neighbours in the fan, and most then need no
correction.

A ray that lands far from the receiver only has to say on which side of it: landing 10 km beside the great circle changes the distance along
it by some 0.1 km. Such a ray is not traced again, but the tilt that it should have had is noted for its neighbours.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, RayPath
from ..tools import geo

Shoot = Callable[[FloatArray, FloatArray, FloatArray], list[RayPath]]
"""Trace rays with these frequencies, elevations and azimuths."""


def track_km(rays: Sequence[RayPath], lat_deg: float, lon_deg: float, azimuth_deg: float) -> tuple[FloatArray, FloatArray]:
    """Where rays end: distance along the great circle, negative behind the transmitter, and to the right of it."""
    start = geo.unit_vector(lat_deg, lon_deg)
    lat, lon = (np.array([getattr(r, n)[-1] for r in rays]) for n in ("lat_deg", "lon_deg"))
    end = geo.unit_vector(lat, lon)
    east, north = geo.east_north(lat_deg, lon_deg)
    az = np.radians(azimuth_deg)
    ahead, right = np.sin(az) * east + np.cos(az) * north, np.cos(az) * east - np.sin(az) * north
    return np.asarray(RE_KM * np.arctan2(end @ ahead, end @ start)), np.asarray(
        RE_KM * np.arcsin(np.clip(end @ right, -1.0, 1.0))
    )


def launch_angles(plane_deg: FloatArray, tilt_rad: FloatArray, azimuth_deg: float) -> tuple[FloatArray, FloatArray]:
    """Elevation and azimuth of rays with an elevation in the plane and a tilt to the right of it."""
    e = np.radians(plane_deg)
    ahead, up, right = np.cos(tilt_rad) * np.cos(e), np.cos(tilt_rad) * np.sin(e), np.sin(tilt_rad)
    elevation = np.degrees(np.arctan2(up, np.hypot(ahead, right)))
    return elevation, (azimuth_deg + np.degrees(np.arctan2(right, ahead))) % 360.0


class Aim:
    """The tilts of the rays traced so far, for each frequency.

    Rays that land farther from ``target_km`` than ``far`` times their distance from the great circle are not corrected.
    """

    def __init__(self, tol_km: float, max_corrections: int, far: float, target_km: float | None) -> None:
        self.tol_km, self.max_corrections, self.far, self.target_km = tol_km, max_corrections, far, target_km
        self.known: dict[float, tuple[FloatArray, FloatArray]] = {}

    def _guess(self, freq_hz: FloatArray, plane_deg: FloatArray) -> FloatArray:
        out = np.zeros(freq_hz.size)
        for f in np.unique(freq_hz).tolist():
            if f in self.known:
                mine = freq_hz == f
                out[mine] = np.interp(plane_deg[mine], *self.known[f])
        return out

    def _learn(self, freq_hz: FloatArray, plane_deg: FloatArray, tilt_rad: FloatArray, landed: npt.NDArray[np.bool_]) -> None:
        for f in np.unique(freq_hz[landed]).tolist():
            mine = landed & (freq_hz == f)
            before = self.known.get(f, (np.zeros(0), np.zeros(0)))
            elevation = np.concatenate([plane_deg[mine], before[0]])
            elevation, first = np.unique(elevation, return_index=True)
            self.known[f] = elevation, np.concatenate([tilt_rad[mine], before[1]])[first]

    def shoot(self, trace: Shoot, freq_hz: FloatArray, plane_deg: FloatArray, start: tuple[float, float, float]) -> list[RayPath]:
        """Trace rays and correct their tilts. A ray that does not come down on the great circle is given as it was at the last try.

        ``start`` is the latitude and longitude of the transmitter and the azimuth of the great circle.
        """
        tilt = self._guess(freq_hz, plane_deg)
        rays = np.empty(freq_hz.size, dtype=object)
        todo, last_tilt, last_miss = np.arange(freq_hz.size), np.full(freq_hz.size, np.nan), np.full(freq_hz.size, np.nan)
        landed = np.zeros(freq_hz.size, dtype=np.bool_)
        for tries in range(self.max_corrections + 1):
            if not todo.size:
                break
            rays[todo] = trace(freq_hz[todo], *launch_angles(plane_deg[todo], tilt[todo], start[2]))
            landed[todo] = [r.landed for r in rays[todo]]
            todo = todo[landed[todo]]
            if not todo.size:
                break
            along, miss = track_km(list(rays[todo]), *start)
            off = np.abs(miss) > self.tol_km
            todo, along, miss = todo[off], along[off], miss[off]
            if not todo.size or tries == self.max_corrections:
                break
            near = np.ones(todo.size, dtype=np.bool_)
            if self.target_km is not None:
                near = np.abs(along - self.target_km) <= self.far * np.abs(miss)
            group = np.array([r.group_path_km[-1] for r in rays[todo]])
            slope = group * np.sinc(along / (np.pi * RE_KM))
            with np.errstate(divide="ignore", invalid="ignore"):
                secant = (miss - last_miss[todo]) / (tilt[todo] - last_tilt[todo])
            slope = np.where(np.isfinite(secant) & (secant > 0.2 * slope) & (secant < 5.0 * slope), secant, slope)
            last_tilt[todo], last_miss[todo] = tilt[todo], miss
            tilt[todo] -= miss / slope
            todo = todo[near]
        self._learn(freq_hz, plane_deg, tilt, landed)
        return list(rays)


__all__ = ["Aim", "launch_angles", "track_km"]
