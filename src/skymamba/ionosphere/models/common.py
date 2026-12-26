# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The common form of every model output, `ModelGrid`, and what the readers share: units, times and file access."""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt

from ...contracts import FloatArray
from ...errors import DataError, GridError, InputError, ValidityWarning
from ...optional import optional_import
from ...parameters import ParameterSet, default_parameters
from ...tools.interp import time_bracket
from ..medium import FieldModel, GridMedium

NEUTRALS = ("n2_m3", "o2_m3", "o_m3", "he_m3", "h_m3")
"""Names of the neutral densities, as the collision functions take them."""
Period = tuple[dt.datetime, dt.datetime]
"""First and last UTC time wanted."""

_TO_SI = {
    "density": {"m-3": 1.0, "m^-3": 1.0, "1/m3": 1.0, "#/m3": 1.0, "cm-3": 1e6, "cm^-3": 1e6, "1/cm3": 1e6, "#/cm3": 1e6},
    "length_km": {"km": 1.0, "m": 1e-3},
    "temperature": {"k": 1.0},
    "pressure": {
        "pa": 1.0,
        "hpa": 100.0,
        "mbar": 100.0,
        "mb": 100.0,
        "millibar": 100.0,
        "level": 100.0,
    },  # "level": CAM's word for hPa
    "time_of_day": {
        "s": 1.0,
        "sec": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "min": 60.0,
        "minutes": 60.0,
        "h": 3600.0,
        "hr": 3600.0,
        "hour": 3600.0,
        "hours": 3600.0,
    },
    "angle": {
        "degrees": 1.0,
        "deg": 1.0,
        "degrees_north": 1.0,
        "degrees_east": 1.0,
        "radians": 180.0 / np.pi,
        "rad": 180.0 / np.pi,
    },
}


@dataclass(frozen=True)
class ModelGrid:
    """Output of an ionosphere model on a regular geographic grid. Fields have the shape ``(time, lat, lon, alt)``."""

    source: str
    """Name of the model."""
    start: dt.datetime
    """Reference time, UTC."""
    time_s: FloatArray
    """Seconds after ``start``, increasing; one value for a single time."""
    lat_deg: FloatArray
    lon_deg: FloatArray
    alt_km: FloatArray
    ne_m3: FloatArray
    te_k: FloatArray | None = None
    """Electron temperature."""
    tn_k: FloatArray | None = None
    """Neutral temperature."""
    neutrals: Mapping[str, FloatArray] = field(default_factory=dict)
    """Number densities, m^-3, with the names in `NEUTRALS`. NaN where the model has no value."""
    nu_hz: FloatArray | None = None
    """Electron collision frequency, from `skymamba.ionosphere.collisions.with_collisions`."""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = (len(self.time_s), len(self.lat_deg), len(self.lon_deg), len(self.alt_km))
        for name, a in self._arrays().items():
            if a.shape != shape:
                raise GridError(f"{self.source} {name} has shape {a.shape}, expected {shape} (time, lat, lon, alt)")
        if unknown := set(self.neutrals) - set(NEUTRALS):
            raise InputError(f"unknown neutrals {sorted(unknown)}; the names are {', '.join(NEUTRALS)}")

    def _arrays(self) -> dict[str, FloatArray]:
        own = {n: getattr(self, n) for n in ("ne_m3", "te_k", "tn_k", "nu_hz")}
        return {n: a for n, a in {**own, **self.neutrals}.items() if a is not None}

    def _changed(self, arrays: Mapping[str, FloatArray], **axes: Any) -> ModelGrid:
        own: dict[str, Any] = {n: a for n, a in arrays.items() if n not in NEUTRALS}
        return replace(self, neutrals={n: a for n, a in arrays.items() if n in NEUTRALS}, **own, **axes)

    def at(self, when: dt.datetime) -> ModelGrid:
        """Return the grid at one UTC time, linear between the two model steps around it."""
        t = seconds_after(self.start, when)
        if not self.time_s[0] <= t <= self.time_s[-1]:
            raise InputError(f"{when} is outside the times read from {self.source} ({self._span()})")
        if len(self.time_s) == 1:
            return self
        i, w = time_bracket(self.time_s, t)
        arrays = {n: (1.0 - w) * a[i : i + 1] + w * a[i + 1 : i + 2] for n, a in self._arrays().items()}
        return self._changed(arrays, start=as_utc(when), time_s=np.zeros(1))

    def region(
        self,
        lat_deg: tuple[float, float] | None = None,
        lon_deg: tuple[float, float] | None = None,
        alt_km: tuple[float, float] | None = None,
    ) -> ModelGrid:
        """Return the part of the grid between the limits (included).

        Longitudes go eastward from the first to the second limit, across the date line or longitude 0 if need be; any convention is
        accepted, and limits 360 degrees apart mean the whole circle. Those returned continue from the first limit, each only once.
        """
        lat, lon, alt = self.lat_deg, self.lon_deg, self.alt_km
        i = np.arange(len(lat)) if lat_deg is None else np.flatnonzero((lat >= lat_deg[0]) & (lat <= lat_deg[1]))
        k = np.arange(len(alt)) if alt_km is None else np.flatnonzero((alt >= alt_km[0]) & (alt <= alt_km[1]))
        j = np.arange(len(lon))
        if lon_deg is not None:
            west, width = lon_deg[0], lon_deg[1] - lon_deg[0]
            if not np.isfinite(width):
                raise InputError(f"the longitude limits must be finite, got {lon_deg}")
            width = 360.0 if abs(width) >= 360.0 else width % 360.0  # noqa: PLR2004
            east = np.mod(np.round(lon - west, 9), 360.0)
            _, once = np.unique(east, return_index=True)  # in order; a repeated longitude is left out
            j = once[east[once] <= width + 1e-9]
            lon = west + east
        if min(len(i), len(j), len(k)) == 0:
            raise InputError(f"no {self.source} grid points between the limits")
        arrays = {n: a[:, i][:, :, j][:, :, :, k] for n, a in self._arrays().items()}
        return self._changed(arrays, lat_deg=lat[i], lon_deg=lon[j], alt_km=alt[k])

    def to_medium(self, *, b_enu_t: npt.ArrayLike | FieldModel | None = None, params: ParameterSet | None = None) -> GridMedium:
        """Return a medium for the solvers. With one time it does not change; with several, its reference time is ``start``."""
        single = len(self.time_s) == 1
        return GridMedium(
            self.lat_deg,
            self.lon_deg,
            self.alt_km,
            self.ne_m3[0] if single else self.ne_m3,
            nu_hz=None if self.nu_hz is None else self.nu_hz[0] if single else self.nu_hz,
            b_enu_t=b_enu_t,
            time_s=None if single else self.time_s,
            params=params,
        )

    def _span(self) -> str:
        first, last = (self.start + dt.timedelta(seconds=float(t)) for t in (self.time_s[0], self.time_s[-1]))
        return f"{first} to {last}"

    def __repr__(self) -> str:
        """Return the sizes, not the arrays."""
        given = [f.name for f in fields(self) if f.name in self._arrays()] + sorted(self.neutrals)
        return f"ModelGrid({self.source}, {self._span()}, {self.ne_m3.shape}, {', '.join(given)})"


def as_utc(when: dt.datetime) -> dt.datetime:
    """Return the same instant as UTC without a time zone; a time without one is taken as UTC."""
    return when if when.tzinfo is None else when.astimezone(dt.UTC).replace(tzinfo=None)


def seconds_after(start: dt.datetime, when: dt.datetime) -> float:
    """Seconds from ``start`` to ``when``."""
    return (as_utc(when) - as_utc(start)).total_seconds()


def steps_for(start: dt.datetime, time_s: FloatArray, period: Period | None, source: str) -> slice:
    """Model steps needed to cover the period: from the last one before it to the first one after it."""
    if not np.all(np.diff(time_s) > 0.0):
        raise DataError(f"the times in the {source} file do not increase")
    if period is None:
        return slice(0, len(time_s))
    t0, t1 = (seconds_after(start, t) for t in period)
    if t1 < t0:
        raise InputError(f"the period ends ({period[1]}) before it starts ({period[0]})")
    if t0 < time_s[0] or t1 > time_s[-1]:
        first, last = (as_utc(start) + dt.timedelta(seconds=float(t)) for t in (time_s[0], time_s[-1]))
        raise InputError(f"the {source} file covers {first} to {last}, not {period[0]} to {period[1]}")
    i = int(np.searchsorted(time_s, t0, side="right")) - 1
    return slice(i, max(i, int(np.searchsorted(time_s, t1, side="left"))) + 1)


def to_si(values: npt.ArrayLike, kind: str, unit: str, what: str) -> FloatArray:
    """Convert to m^-3, km, K, Pa, s or degrees. ``unit`` is what the file says; an unknown one raises rather than being guessed."""
    try:
        factor = _TO_SI[kind][unit.strip().lower().replace("**", "^").replace(" ", "")]
    except KeyError as e:
        raise DataError(f"{what} has the unit {unit!r}; known are {', '.join(_TO_SI[kind])}") from e
    return np.asarray(np.asarray(values, dtype=float) * factor)


def utc_from(numbers: Iterable[Any]) -> dt.datetime:
    """Time from year, month, day and, if there are more numbers, hour, minute, second."""
    year, month, day, hour, minute, second = ([int(v) for v in numbers] + [0, 0, 0])[:6]
    return dt.datetime(year, month, day, hour, minute, second)


def check_axes(lat: FloatArray, lon: FloatArray, alt: FloatArray, params: ParameterSet | None = None) -> None:
    """Refuse places that do not exist, before a model is run for them."""
    highest = (params or default_parameters()).number("limits.max_alt_km")
    if not (lat.size and np.all(np.abs(lat) <= 90.0)):  # noqa: PLR2004 (NaN fails too)
        raise InputError("lat_deg must be between -90 and 90")
    if not (lon.size and np.all(np.isfinite(lon))):
        raise InputError("lon_deg must be finite")
    if not (alt.size and np.all(np.isfinite(alt)) and np.max(alt) <= highest):
        raise InputError(f"alt_km must be finite and at most {highest:.6g} km: is it in metres?")


def check_flux(params: ParameterSet | None = None, **flux: float) -> None:
    """Refuse a solar radio flux that cannot be one."""
    lowest = (params or default_parameters()).number("limits.min_f107_sfu")
    for name, value in flux.items():
        if not (np.isfinite(value) and value >= lowest):
            raise InputError(f"{name}={value} must be finite and at least {lowest:g} solar flux units (1e-22 W m^-2 Hz^-1)")


def finished(grid: ModelGrid) -> ModelGrid:
    """Warn when the largest density is not that of an ionosphere: a unit is probably wrong."""
    peak = float(np.nanmax(grid.ne_m3)) if np.isfinite(grid.ne_m3).any() else np.nan
    if not 1.0e9 < peak < 1.0e14:  # noqa: PLR2004 (from a weak night E layer to ten times the largest F layer)
        warnings.warn(f"the largest density of {grid.source} is {peak:.3g} m^-3: check the units", ValidityWarning, stacklevel=3)
    return grid


class NetcdfFile:
    """A netCDF file whose variables are read by name, in the order of axes asked for, in SI units."""

    def __init__(self, path: str | Path, source: str) -> None:
        self.path, self.source = Path(path), source
        try:
            self._data = optional_import("netCDF4", "models").Dataset(str(path))
        except OSError as e:
            raise DataError(f"cannot read {path} as a {source} netCDF file: {e}") from e

    def __enter__(self) -> NetcdfFile:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self._data.close()

    def __contains__(self, name: str) -> bool:
        return name in self._data.variables

    def attribute(self, name: str) -> str:
        """Return an attribute of the file."""
        if name not in self._data.ncattrs():
            raise DataError(f"{self.path.name} has no attribute {name!r}: not the {self.source} file expected")
        return str(self._data.getncattr(name))

    def _variable(self, name: str) -> Any:
        if name not in self:
            found = ", ".join(list(self._data.variables)[:20]) or "no variables"
            raise DataError(f"{self.path.name} has no variable {name!r}: not the {self.source} file expected. It holds {found}")
        return self._data.variables[name]

    def unit(self, name: str) -> str | None:
        """Return the unit attribute of a variable, if there is one."""
        return getattr(self._variable(name), "units", None)

    def numbers(self, name: str) -> FloatArray:
        """Return a variable as it is stored; missing values become NaN."""
        return _plain(self._variable(name)[...])

    def axis(self, name: str, kind: str, unit: str) -> FloatArray:
        """Return a coordinate. ``unit`` is used when the file gives none."""
        return to_si(self.numbers(name), kind, self.unit(name) or unit, f"{name} in {self.path.name}")

    def field(self, name: str, order: Sequence[str], kind: str, unit: str, steps: slice | None = None) -> FloatArray:
        """Return a variable in SI units; see `field_as_stored`. ``unit`` is used when the file gives none."""
        return to_si(self.field_as_stored(name, order, steps), kind, self.unit(name) or unit, f"{name} in {self.path.name}")

    def field_as_stored(self, name: str, order: Sequence[str], steps: slice | None = None) -> FloatArray:
        """Return a variable with its axes in the order of the coordinates named in ``order``; ``steps`` selects from the first."""
        variable = self._variable(name)
        wanted = [self._variable(c).dimensions[0] for c in order]
        if sorted(variable.dimensions) != sorted(wanted):
            raise DataError(f"{name} in {self.path.name} has the axes {variable.dimensions}, expected {tuple(wanted)}")
        cut = tuple(steps if steps is not None and d == wanted[0] else slice(None) for d in variable.dimensions)
        return np.transpose(_plain(variable[cut]), [variable.dimensions.index(d) for d in wanted])


def _plain(values: Any) -> FloatArray:
    return np.asarray(np.ma.filled(np.ma.asarray(values, dtype=float), np.nan))


def joined(grids: Sequence[ModelGrid]) -> ModelGrid:
    """Join grids of single times, from one file each, in order of time. Their axes must agree."""
    ordered = sorted(grids, key=lambda g: g.start)
    first = ordered[0]
    for g in ordered[1:]:
        for axis in ("lat_deg", "lon_deg", "alt_km"):
            if not np.array_equal(getattr(g, axis), getattr(first, axis)):
                raise DataError(f"the {first.source} files have different {axis}")
    time_s = np.array([seconds_after(first.start, g.start) for g in ordered])
    if not np.all(np.diff(time_s) > 0.0):
        raise DataError(f"two {first.source} files are for the same time")
    arrays = {n: np.concatenate([g._arrays()[n] for g in ordered]) for n in first._arrays()}
    return first._changed(arrays, time_s=time_s)


def as_paths(files: str | Path | Sequence[str | Path], source: str) -> list[Path]:
    """Return a list of paths from one or several."""
    paths = [Path(files)] if isinstance(files, str | Path) else [Path(f) for f in files]
    if not paths:
        raise InputError(f"no {source} file given")
    return paths


__all__ = ["NEUTRALS", "ModelGrid", "Period"]
