# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""WACCM-X history files (netCDF).

Layout, as found in a real file: fields ``(time, lev, lat, lon)`` on pressure
levels ``lev`` (hPa); ``e`` the electron mixing ratio (mol/mol), ``T``, ``TElec`` in K, ``Z3GM`` the geometric height of the
levels in m; ``time`` in seconds of the day, which starts again at zero after midnight. The variables carry no units; those used
here, if a file has none, are the ones CAM gives them in its source (``dpie_coupling.F90``: Z3GM in m, OpDens in cm^-3).

The number density is ``e p / (k T)``. Check on that file: the same formula applied to its O+ mixing ratio gives the O+ density the file
holds as ``OpDens``, with a median difference of 0.01 % and 99 % of the points within 1 %.

The heights of the levels differ from column to column. Each column is interpolated to common heights, linearly in the logarithm of
the densities and linearly in the temperatures.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from ...constants import KB_J_K
from ...contracts import FloatArray
from ...errors import DataError, InputError
from ...tools.interp import interp_in_groups
from .common import ModelGrid, NetcdfFile, Period, as_utc, finished, steps_for

_GASES = {"N2": "n2_m3", "O2": "o2_m3", "O": "o_m3", "H": "h_m3"}
_ORDER = ("time", "lat", "lon", "lev")
_LOWEST_KM = 50.0  # there are no electrons that matter to HF below this
_DAY_S = 86400.0


def read_waccm(path: str | Path, day: dt.datetime, period: Period | None, alt_km: FloatArray | None = None) -> ModelGrid:
    """Read a WACCM-X file.

    Parameters
    ----------
    path
        NetCDF file.
    day
        UTC day of the first step: the file has only the seconds of the day.
    period
        First and last UTC time wanted (the same twice for one time). None reads the whole file.
    alt_km
        Heights wanted. None: the mean heights of the model levels from 50 km up, as far as every column reaches.
    """
    midnight = as_utc(day).replace(hour=0, minute=0, second=0, microsecond=0)
    with NetcdfFile(path, "WACCM-X") as f:
        if "since" in (unit := f.unit("time") or ""):
            raise DataError(f"time is in {unit!r}; this reader knows files with the seconds of the day")
        time_s = _continued(f.axis("time", "time_of_day", "s"))
        steps = steps_for(midnight, time_s, period, "WACCM-X")
        height_km, up = _upward(f.field("Z3GM", _ORDER, "length_km", "m", steps))
        tn = f.field("T", _ORDER, "temperature", "K", steps)[..., up]
        pressure_pa = f.axis("lev", "pressure", "hPa")[up]
        air_m3 = pressure_pa / (KB_J_K * tn)
        ratios = {"ne_m3": "e", **{name: gas for gas, name in _GASES.items() if gas in f}}
        fields = {name: _ratio(f, gas, steps)[..., up] * air_m3 for name, gas in ratios.items()}
        temperatures = {"tn_k": tn}
        if "TElec" in f:
            temperatures["te_k"] = f.field("TElec", _ORDER, "temperature", "K", steps)[..., up]
        lat, lon = f.axis("lat", "angle", "degrees"), f.axis("lon", "angle", "degrees")
    alt = _common_levels(height_km) if alt_km is None else np.asarray(alt_km, dtype=float)
    densities = {n: np.exp(_to_levels(height_km, np.log(np.maximum(v, 1e-30)), alt)) for n, v in fields.items()}
    return finished(
        ModelGrid(
            source="WACCM-X",
            start=midnight,
            time_s=time_s[steps],
            lat_deg=lat,
            lon_deg=lon,
            alt_km=alt,
            ne_m3=densities.pop("ne_m3"),
            neutrals=densities,
            meta={"file": str(path)},
            **{n: _to_levels(height_km, v, alt) for n, v in temperatures.items()},
        )
    )


def _continued(seconds: FloatArray) -> FloatArray:
    """Seconds that go on after midnight."""
    return np.asarray(seconds + _DAY_S * np.r_[0.0, np.cumsum(np.diff(seconds) < 0.0)])


def _upward(km: FloatArray) -> tuple[FloatArray, slice]:
    """Heights from the lowest level up, and the slice that puts any other field in that order."""
    order = slice(None, None, -1 if km[..., 0].mean() > km[..., -1].mean() else 1)
    km = km[..., order]
    if not np.all(np.diff(km, axis=-1) > 0.0):
        raise DataError("the heights Z3GM of the WACCM-X levels do not increase from level to level")
    return km, order


def _ratio(f: NetcdfFile, name: str, steps: slice) -> FloatArray:
    unit = f.unit(name)
    if unit not in (None, "mol/mol"):
        raise DataError(f"{name} in {f.path.name} has the unit {unit!r}, expected mol/mol")
    return f.field_as_stored(name, _ORDER, steps)


def _common_levels(height_km: FloatArray) -> FloatArray:
    mean = height_km.reshape(-1, height_km.shape[-1]).mean(axis=0)
    low, high = max(_LOWEST_KM, float(np.max(height_km[..., 0]))), float(np.min(height_km[..., -1]))
    return mean[(mean >= low) & (mean <= high)]


def _to_levels(height_km: FloatArray, values: FloatArray, alt_km: FloatArray) -> FloatArray:
    if alt_km[0] < np.max(height_km[..., 0]) or alt_km[-1] > np.min(height_km[..., -1]):
        low, high = np.max(height_km[..., 0]), np.min(height_km[..., -1])
        raise InputError(
            f"every WACCM-X column reaches from {low:.1f} to {high:.1f} km, asked for {alt_km[0]:g} to {alt_km[-1]:g}"
        )
    columns = height_km.shape[:-1]
    number = np.arange(int(np.prod(columns)))
    group = np.repeat(number, height_km.shape[-1])
    at = np.broadcast_to(alt_km, (len(number), len(alt_km)))
    out = interp_in_groups(group, height_km.ravel(), values.ravel(), np.broadcast_to(number[:, None], at.shape), at)
    return out.reshape(*columns, len(alt_km))


__all__ = ["read_waccm"]
