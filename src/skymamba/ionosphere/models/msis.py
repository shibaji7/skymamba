# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Neutral densities and temperature from NRLMSIS 2.1, through the package pymsis.

Solar flux and Ap are arguments: nothing is downloaded.

The MSIS code of the U.S. Naval Research Laboratory (NRL) that pymsis runs has its own licence: research, academic and non-profit use is
allowed, commercial use is not without contacting NRL (https://github.com/SWxTREC/pymsis/blob/main/MSIS2_LICENSE, see NOTICE.md). It is
an optional package, installed only by the extra ``skymamba[msis]``, and no part of it is in skymamba.

Reference: Emmert et al. (2022), NRLMSIS 2.1, J. Geophys. Res. Space Physics 127, e2022JA030896, doi:10.1029/2022JA030896.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from ...contracts import FloatArray
from ...errors import InputError
from ...optional import optional_import
from .common import NEUTRALS, ModelGrid, as_utc, check_axes, check_flux

_AP_VALUES = 7
_COLUMNS = {"n2_m3": "N2", "o2_m3": "O2", "o_m3": "O", "he_m3": "HE", "h_m3": "H"}


@dataclass(frozen=True)
class NeutralAtmosphere:
    """Neutral atmosphere on a grid, ``(time, lat, lon, alt)``."""

    tn_k: FloatArray
    densities_m3: dict[str, FloatArray]
    """Number densities with the names in `skymamba.ionosphere.models.common.NEUTRALS`. Zero for a gas that MSIS leaves out at a height."""


def msis_atmosphere(
    times: Sequence[dt.datetime],
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    alt_km: npt.ArrayLike,
    *,
    f107: float,
    f107a: float,
    ap: float | Sequence[float],
) -> NeutralAtmosphere:
    """Neutral atmosphere from NRLMSIS 2.1.

    Parameters
    ----------
    times
        UTC times.
    lat_deg, lon_deg, alt_km
        Axes of the grid.
    f107, f107a
        F10.7 of the day before and its mean over 81 days, in solar flux units (1e-22 W m^-2 Hz^-1), as observed.
    ap
        Daily Ap; or seven values, and MSIS then follows a storm through the last days: daily Ap, the 3-hour ap at the time, 3, 6 and 9
        hours before it, and the means of the eight 3-hour values from 12 to 33 and from 36 to 57 hours before it. The seven values
        are used for all ``times``, so ask for one time per call unless they are the same.
    """
    lat, lon, alt = (np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km))
    check_axes(lat, lon, alt)
    check_flux(f107=f107, f107a=f107a)
    history, storm = _ap_history(ap)
    pymsis = optional_import("pymsis", "msis")
    n = len(times)
    stamps = np.array([as_utc(t) for t in times], dtype="datetime64[us]")
    flux = np.full(n, float(f107)), np.full(n, float(f107a))
    activity = -1 if storm else 1  # the switch of MSIS that makes it read more than the daily Ap
    out = pymsis.calculate(stamps, lon, lat, alt, *flux, [history] * n, version=2.1, geomagnetic_activity=activity)
    out = np.moveaxis(np.asarray(out, dtype=float).reshape(n, len(lon), len(lat), len(alt), -1), 1, 2)
    column = pymsis.Variable
    return NeutralAtmosphere(
        tn_k=out[..., column.TEMPERATURE],
        densities_m3={name: np.nan_to_num(out[..., getattr(column, gas)], nan=0.0) for name, gas in _COLUMNS.items()},
    )


def _ap_history(ap: npt.ArrayLike) -> tuple[list[float], bool]:
    """Return the seven values of MSIS, and whether they were given as such."""
    try:
        values = np.asarray(ap, dtype=float)
    except (TypeError, ValueError):
        values = np.zeros(0)
    if values.shape not in ((), (_AP_VALUES,)) or not np.all(values >= 0.0) or not np.all(np.isfinite(values)):
        raise InputError(f"ap must be one number or {_AP_VALUES}, finite and not negative; got ap={ap!r}")
    return np.broadcast_to(values, _AP_VALUES).tolist(), values.ndim == 1


def add_msis(grid: ModelGrid, *, f107: float, f107a: float, ap: float | Sequence[float]) -> ModelGrid:
    """Return a model grid with the neutral temperature and densities it lacks taken from NRLMSIS 2.1.

    What the model itself has is kept; only missing fields, and NaN inside a field, are filled.
    """
    times = [grid.start + dt.timedelta(seconds=float(t)) for t in grid.time_s]
    msis = msis_atmosphere(times, grid.lat_deg, grid.lon_deg, grid.alt_km, f107=f107, f107a=f107a, ap=ap)
    neutrals = {n: _filled(grid.neutrals.get(n), msis.densities_m3[n]) for n in NEUTRALS}
    return replace(grid, tn_k=_filled(grid.tn_k, msis.tn_k), neutrals=neutrals)


def _filled(own: FloatArray | None, other: FloatArray) -> FloatArray:
    return other if own is None else np.where(np.isnan(own), other, own)


__all__ = ["NeutralAtmosphere", "add_msis", "msis_atmosphere"]
