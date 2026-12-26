# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""SAMI3 output on a geographic grid (netCDF).

Layout, as found in a real file: ``dene0(nt, nl, ny, nx)`` in cm^-3 with the
axes time, longitude, height, latitude; ``time`` in hours from the start of the run, ``alt0`` in km, ``lat0`` and ``lon0`` in
degrees. The file does not say when the run starts, so the caller must. Checked on that file.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from ...errors import DataError
from .common import ModelGrid, NetcdfFile, Period, as_utc, finished, steps_for

_HOURS = {"hrs", "hr", "h", "hour", "hours"}


def read_sami(path: str | Path, start: dt.datetime, period: Period | None) -> ModelGrid:
    """Read a SAMI3 file.

    Parameters
    ----------
    path
        NetCDF file.
    start
        UTC time of the hour zero of the run.
    period
        First and last UTC time wanted (the same twice for one time): only the steps around them are read. None reads the whole file,
        which can be tens of GB.
    """
    with NetcdfFile(path, "SAMI3") as f:
        unit = f.unit("time") or "hours"
        if unit.lower() not in _HOURS:
            raise DataError(f"time in {f.path.name} has the unit {unit!r}, expected hours")
        time_s = f.numbers("time") * 3600.0
        steps = steps_for(start, time_s, period, "SAMI3")
        return finished(
            ModelGrid(
                source="SAMI3",
                start=as_utc(start),
                time_s=time_s[steps],
                lat_deg=f.axis("lat0", "angle", "degrees"),
                lon_deg=f.axis("lon0", "angle", "degrees"),
                alt_km=f.axis("alt0", "length_km", "km"),
                ne_m3=f.field("dene0", ("time", "lat0", "lon0", "alt0"), "density", "cm-3", steps),
                meta={"file": str(path)},
            )
        )


__all__ = ["read_sami"]
