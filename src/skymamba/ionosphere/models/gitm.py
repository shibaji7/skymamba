# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""GITM output, as netCDF or as IDL save files.

Layouts, as found in real files:

- netCDF, many times in one file: ``dene(time, alt, lat, lon)`` in m^-3, ``tn`` in K, ``glat``, ``glon`` in
  degrees, ``alt``, and the UTC time as ``year``, ``month``, ``day``, ``hour``, ``minute``. The file says that ``alt`` is in km
  while its values run from 100000 to 825209: they are metres, and the reader takes them as such, with a warning.
- IDL save files, one time per file: ``eden(alt, lat, lon)`` in m^-3, ``temp`` the neutral temperature
  in K, ``alt`` in m, ``lon`` in radians, ``lat`` in degrees, ``itime1`` the UTC time as six integers. The files have no units;
  the ones here follow from the values.

Checked on both. GITM's own binary files (``3DALL_*.bin``) are not read. The mass density in these files is not split into gases: add
neutral densities with `skymamba.ionosphere.models.msis.add_msis`.

The grid of GITM starts near 100 km: there is no D region, and little of the E region, in it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import readsav

from ...contracts import FloatArray
from ...errors import DataError, ValidityWarning
from .common import ModelGrid, NetcdfFile, Period, as_paths, finished, joined, seconds_after, steps_for, utc_from

_ORDER = ("time", "glat", "glon", "alt")
_CLOCK = ("year", "month", "day", "hour", "minute")
_HIGHEST_KM = 1.0e4  # GITM ends below 1000 km


def read_gitm(files: str | Path | Sequence[str | Path], period: Period | None = None) -> ModelGrid:
    """Read GITM output.

    Parameters
    ----------
    files
        One netCDF file, or one or more IDL save files (one time each).
    period
        First and last UTC time wanted, for a netCDF file: only the steps around them are read. None reads everything.
    """
    paths = as_paths(files, "GITM")
    if all(p.suffix == ".sav" for p in paths):
        return finished(joined([_read_sav(p) for p in paths]))
    if len(paths) > 1:
        raise DataError("give one GITM netCDF file, or several .sav files")
    return finished(_read_netcdf(paths[0], period))


def _read_netcdf(path: Path, period: Period | None) -> ModelGrid:
    with NetcdfFile(path, "GITM") as f:
        clock = np.stack([f.numbers(n) for n in _CLOCK], axis=-1).astype(int)
        times = [utc_from(row) for row in clock]
        time_s = np.array([seconds_after(times[0], t) for t in times])
        steps = steps_for(times[0], time_s, period, "GITM")
        return ModelGrid(
            source="GITM",
            start=times[0],
            time_s=time_s[steps],
            lat_deg=f.axis("glat", "angle", "degrees"),
            lon_deg=f.axis("glon", "angle", "degrees"),
            alt_km=_height_km(f.axis("alt", "length_km", "m"), path.name),
            ne_m3=f.field("dene", _ORDER, "density", "m-3", steps),
            tn_k=f.field("tn", _ORDER, "temperature", "K", steps) if "tn" in f else None,
            meta={"file": str(path)},
        )


def _height_km(alt: FloatArray, name: str) -> FloatArray:
    if np.max(alt) < _HIGHEST_KM:
        return alt
    warnings.warn(f"{name} gives heights up to {np.max(alt):.0f} 'km': taken as metres", ValidityWarning, stacklevel=4)
    return alt / 1000.0


def _read_sav(path: Path) -> ModelGrid:
    try:
        data: dict[str, Any] = readsav(str(path))
    except Exception as e:  # scipy raises plain Exception for a file that is not a save file
        raise DataError(f"cannot read {path} as an IDL save file: {e}") from e
    if missing := {"itime1", "lon", "lat", "alt", "eden"} - set(data):
        raise DataError(f"{path.name} has no {', '.join(sorted(missing))}: not a GITM 3D file. It holds {', '.join(data)}")
    lat, lon, alt = (np.asarray(data[n], dtype=float) for n in ("lat", "lon", "alt"))
    shape = (len(alt), len(lat), len(lon))
    if data["eden"].shape != shape:
        raise DataError(f"eden in {path.name} has shape {data['eden'].shape}, expected {shape} (alt, lat, lon)")
    fields = {n: np.moveaxis(np.asarray(data[n], dtype=float), 0, -1)[None] for n in ("eden", "temp") if n in data}
    return ModelGrid(
        source="GITM",
        start=utc_from(data["itime1"]),
        time_s=np.zeros(1),
        lat_deg=_degrees(lat, 0.5 * np.pi),
        lon_deg=_degrees(lon, 2.0 * np.pi),
        alt_km=alt / 1000.0,
        ne_m3=fields["eden"],
        tn_k=fields.get("temp"),
        meta={"file": str(path)},
    )


def _degrees(angle: FloatArray, largest_rad: float) -> FloatArray:
    """The same files hold one axis in radians and the other in degrees: tell them apart by the range (the grid is global)."""
    return np.degrees(angle) if np.abs(angle).max() <= largest_rad else angle


__all__ = ["read_gitm"]
