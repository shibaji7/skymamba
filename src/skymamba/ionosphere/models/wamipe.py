# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""WAM-IPE output on the geographic grid (netCDF, one time per file).

Layout, as found in a real file (``ipe.YYYYMMDD_HHMMSS.nc``): fields ``(alt, lat, lon)`` with units in the file;
``electron_density``, ``N2_Density``, ``O2_Density``, ``O_Density`` in m^-3, ``temp_neutral``, ``electron_temperature`` in K;
the UTC time in the attribute ``fcst_date``. Checked on that file.

IPE starts at 90 km. Below it the file holds zeros: the density stays zero there, while temperatures and neutral densities become NaN
(not known); `skymamba.ionosphere.models.msis.add_msis` fills them. The model's internal files on magnetic flux tubes
(``IPE_State.apex.*.h5``) are not read.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...contracts import FloatArray
from ...errors import DataError
from .common import ModelGrid, NetcdfFile, as_paths, finished, joined

_ORDER = ("lat", "lon", "alt")
_GASES = {"n2_m3": "N2_Density", "o2_m3": "O2_Density", "o_m3": "O_Density"}


def read_wamipe(files: str | Path | Sequence[str | Path]) -> ModelGrid:
    """Read one or more geographic WAM-IPE files."""
    return finished(joined([_read(p) for p in as_paths(files, "WAM-IPE")]))


def _read(path: Path) -> ModelGrid:
    with NetcdfFile(path, "WAM-IPE") as f:
        stamp = f.attribute("fcst_date")
        try:
            start = dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S")
        except ValueError as e:
            raise DataError(f"fcst_date in {path.name} is {stamp!r}, expected YYYYMMDD_HHMMSS") from e
        return ModelGrid(
            source="WAM-IPE",
            start=start,
            time_s=np.zeros(1),
            lat_deg=f.axis("lat", "angle", "degrees"),
            lon_deg=f.axis("lon", "angle", "degrees"),
            alt_km=f.axis("alt", "length_km", "km"),
            ne_m3=f.field("electron_density", _ORDER, "density", "m-3")[None],
            te_k=_known(f.field("electron_temperature", _ORDER, "temperature", "K")),
            tn_k=_known(f.field("temp_neutral", _ORDER, "temperature", "K")),
            neutrals={n: _known(f.field(v, _ORDER, "density", "m-3")) for n, v in _GASES.items() if v in f},
            meta={"file": str(path)},
        )


def _known(values: FloatArray) -> FloatArray:
    return np.where(values > 0.0, values, np.nan)[None]


__all__ = ["read_wamipe"]
