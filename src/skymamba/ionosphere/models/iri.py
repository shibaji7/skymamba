# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Climatology of the ionosphere from PyIRI, a Python form of the International Reference Ionosphere.

F10.7 is an argument: nothing is downloaded. PyIRI gives monthly median conditions for a level of solar activity, not the state of a
given day; sporadic E is left out.

PyIRI scales the thickness of the F1 layer by the largest F1 probability among the points and times of one call. It is made for the
whole globe ("whole-globe approach"), where that largest value is the one at the subsolar point, the same at every time. For a region
alone the F1 layer would be too thick, and the density between the E and F2 peaks several times too high (3.6 times at 130 km over
40 N 90 E at sunset). `iri_grid` therefore adds the subsolar point to every call and drops it again, so that the density at a point is
that of the global grid and does not depend on what else is asked for.

References: Forsythe et al. (2024), PyIRI: Whole-globe approach to the International Reference Ionosphere modeling implemented in
Python, Space Weather 22, e2023SW003739, doi:10.1029/2023SW003739. PyIRI is under the MIT licence.
"""

from __future__ import annotations

import datetime as dt
import inspect
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ...contracts import FloatArray
from ...errors import InputError
from ...optional import optional_import
from ...parameters import ParameterSet
from ..medium import FieldModel, GridMedium
from .common import ModelGrid, as_utc, check_axes, check_flux, finished, seconds_after


def iri_grid(
    times: Sequence[dt.datetime], lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, *, f107: float
) -> ModelGrid:
    """Electron density from PyIRI on a grid.

    Parameters
    ----------
    times
        UTC times, increasing.
    lat_deg, lon_deg, alt_km
        Axes of the grid.
    f107
        F10.7 in solar flux units; the climatology is meant for its 12-month mean rather than for the value of the day.
    """
    check_flux(f107=f107)
    clock = [as_utc(t) for t in times]
    time_s = np.array([seconds_after(clock[0], t) for t in clock]) if clock else np.zeros(0)
    if len(clock) == 0 or np.any(np.diff(time_s) <= 0.0):
        raise InputError("times must be one or more increasing UTC times")
    lat, lon, alt = (np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km))
    check_axes(lat, lon, alt)
    lat2, lon2 = (v.ravel() for v in np.meshgrid(lat, lon, indexing="ij"))
    parts = []
    for day in sorted({t.date() for t in clock}):
        hours = np.array([seconds_after(dt.datetime.combine(day, dt.time()), t) / 3600.0 for t in clock if t.date() == day])
        parts.append(_density_of_day(day, hours, lat2, lon2, alt, f107))
    ne = np.moveaxis(np.concatenate(parts), 1, -1).reshape(len(clock), len(lat), len(lon), len(alt))
    return finished(ModelGrid("PyIRI", clock[0], time_s, lat, lon, alt, ne, meta={"f107": f107}))


def _density_of_day(
    day: dt.date, hours: FloatArray, lat: FloatArray, lon: FloatArray, alt: FloatArray, f107: float
) -> FloatArray:
    """Density in m^-3, ``(time, alt, point)``."""
    library = optional_import("PyIRI.sh_library", "models")
    density = library.IRI_density_1day
    choice = {"old_output": True} if "old_output" in inspect.signature(density).parameters else {}
    start = dt.datetime.combine(day, dt.time())
    sun_lon, sun_lat = library.find_subsolar(start + dt.timedelta(hours=float(hours[0])), "to180")  # see the notes of the module
    lon, lat = np.append(np.mod(lon + 180.0, 360.0) - 180.0, sun_lon), np.append(lat, sun_lat)
    result = density(day.year, day.month, day.day, hours, lon, lat, alt, f107, **choice)
    return np.asarray(result[-1], dtype=float)[..., :-1]


def iri_medium(
    times: Sequence[dt.datetime],
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    alt_km: npt.ArrayLike,
    *,
    f107: float,
    b_enu_t: npt.ArrayLike | FieldModel | None = None,
    params: ParameterSet | None = None,
) -> GridMedium:
    """`iri_grid` as a medium, whose reference time is the first of ``times``."""
    return iri_grid(times, lat_deg, lon_deg, alt_km, f107=f107).to_medium(b_enu_t=b_enu_t, params=params)


__all__ = ["iri_grid", "iri_medium"]
