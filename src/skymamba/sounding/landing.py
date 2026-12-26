# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Where rays of one frequency land: coverage against elevation, and the skip distance.

The skip distance is the shortest distance ahead of the transmitter at which a ray of one hop lands. Low and high ray are one ray there.
Rays are those of `skymamba.raytrace.ray2d`: no magnetic field, and no deflection out of the great-circle plane.

**The magnetic field** counts if a ``mode`` is asked for. Then the rays are those of the O or the X wave in three dimensions
(`skymamba.raytrace.magnetoionic`), and they leave the great circle. `skip_distance` aims each of them so that it lands on it. `coverage`
starts them exactly as asked, and tells how far beside the great circle they land. This part is experimental, and takes longer.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S
from ..contracts import Medium, Mode, RayPath
from ..errors import InputError
from ..parameters import ParameterSet, default_parameters
from ._common import warn_once
from ._fan import Plane, Search, checked_frequency, checked_place, first_elevations, shortest_landing, side_by_side
from ._layers import Layer
from .table import Table, make_table

_COVERAGE_UNITS = {
    "elevation_deg": "deg",
    "status": "",
    "layer": "",
    "ground_distance_km": "km",
    "group_path_km": "km",
    "delay_ms": "ms",
    "apex_km": "km",
}


class Limit(enum.StrEnum):
    """What makes a ray the one that lands nearest."""

    MERGE = "merge"
    """Low and high ray come together."""
    HORIZON = "horizon"
    """It is the lowest ray looked at (``sounding.min_elevation_deg``): a lower one would land nearer still."""
    CUT = "cut"
    """Maximum usable frequency only: the ray is the last of its branch, next to penetration or to a layer that hides the rest."""
    VERTICAL = "vertical"
    """Steep rays come back too: there is no skip zone."""


@dataclass(frozen=True)
class SkipDistance:
    """The nearest landing point of one hop."""

    freq_hz: float
    distance_km: float
    """0 if steep rays come back, NaN if no ray lands."""
    elevation_deg: float
    layer: Layer | None
    """Layer in which the ray turns, None if no ray lands."""
    limit: Limit | None
    ray: RayPath | None
    """A ray traced within a small part of a degree of ``elevation_deg``."""


def coverage(
    medium: Medium,
    freq_hz: float,
    azimuth_deg: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    elevation_deg: npt.ArrayLike | None = None,
    mode: Mode | str = Mode.ISOTROPIC,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> Table:
    """Landing distance of one hop against elevation.

    Parameters
    ----------
    medium, freq_hz, azimuth_deg, tx_lat_deg, tx_lon_deg, time_s
        As in `skymamba.raytrace.ray2d.trace_plane`.
    elevation_deg
        Launch angles (None: from ``sounding.min_elevation_deg`` to 90 in steps of ``sounding.elevation_step_deg``).
    mode
        ``"isotropic"`` ignores the magnetic field. ``"O"`` or ``"X"`` takes the rays of that wave. It needs a medium with ``b_t``, and
        for X a frequency above the gyrofrequency. Experimental.
    params
        Settings (None: the shipped ones).

    Returns
    -------
    Table
        One row for each ray, also for those that do not land: ``status`` is that of `skymamba.contracts.RayStatus`, and numbers that
        belong to the landing are NaN. ``ground_distance_km`` is negative for a ray that lands behind the transmitter.
        With the mode O or X there is one more column, ``beside_km``: the distance from the great circle, positive to the right of it.
    """
    p = default_parameters() if params is None else params
    checked_place(tx_lat_deg, tx_lon_deg)
    search = Search.read(p)
    if elevation_deg is None:
        elevation = first_elevations(search)
    else:
        elevation = np.unique(np.asarray(elevation_deg, dtype=float))
    wave = Mode(mode)
    plane = Plane(medium, float(tx_lat_deg), float(tx_lon_deg), float(azimuth_deg), float(time_s), p, mode=wave, aimed=False)
    with warn_once():
        fan = plane.shoot(checked_frequency(freq_hz), elevation)
    rows = []
    field = wave is not Mode.ISOTROPIC
    for el, distance, layer, ray in zip(*fan, strict=True):
        group = float(ray.group_path_km[-1]) if ray.landed else np.nan
        row = (el, ray.status.value, layer or "", distance, group, group / C_KM_S * 1e3, ray.meta["apex_km"] if layer else np.nan)
        rows.append((*row, plane.beside_km(ray) if ray.landed else np.nan) if field else row)
    units = _COVERAGE_UNITS | ({"beside_km": "km"} if field else {})
    return make_table("coverage", units, rows, _about(plane) | {"freq_hz": float(freq_hz)})


def _about(plane: Plane) -> dict[str, float | str]:
    return {
        "tx_lat_deg": plane.lat_deg,
        "tx_lon_deg": plane.lon_deg,
        "azimuth_deg": plane.azimuth_deg,
        "mode": plane.mode.value,
        "time_s": plane.time_s,
        "parameters": plane.params.fingerprint(),
    }


def skip_distance(
    medium: Medium,
    freq_hz: float,
    azimuth_deg: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    layer: Layer | str | None = None,
    mode: Mode | str = Mode.ISOTROPIC,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> SkipDistance:
    """Find the shortest distance at which a ray of one hop lands.

    Parameters
    ----------
    medium, freq_hz, azimuth_deg, tx_lat_deg, tx_lon_deg, mode, time_s, params
        As in `coverage`.
    layer
        Look only at rays that turn in this layer, ``"E"``, ``"Es"`` or ``"F"`` (None: all).
    """
    p = default_parameters() if params is None else params
    checked_place(tx_lat_deg, tx_lon_deg)
    f = checked_frequency(freq_hz)
    if not np.isfinite(azimuth_deg):
        raise InputError("azimuth_deg must be finite")
    plane = Plane(medium, float(tx_lat_deg), float(tx_lon_deg), float(azimuth_deg), float(time_s), p, mode=Mode(mode))
    with warn_once():
        found = side_by_side(plane, [(f, shortest_landing(Search.read(p), None if layer is None else Layer(layer)))], 1)[0]
    if found is None:
        return SkipDistance(f, np.nan, np.nan, None, None, None)
    elevation = found.elevation_deg if plane.mode is Mode.ISOTROPIC else found.ray.meta["elevation_deg"]
    if found.distance_km == 0 or found.overhead:
        return SkipDistance(f, 0.0, elevation, found.layer, Limit.VERTICAL, found.ray)
    return SkipDistance(f, found.distance_km, elevation, found.layer, Limit.HORIZON if found.at_edge else Limit.MERGE, found.ray)


__all__ = ["Limit", "SkipDistance", "coverage", "skip_distance"]
