# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""GEMINI3D output (HDF5), interpolated from its magnetic grid to a geographic grid.

Layouts, as found in real files:

- GEMINI's own files: ``simgrid.h5`` with ``glat``, ``glon``, ``alt`` (m), ``theta``, ``phi``, all ``(x3, x2, x1)``; one file per time with
  ``nsall(species, x3, x2, x1)`` in m^-3 (the last species is the electrons), ``Tsall`` in K, ``time/ymd`` and ``time/UThour``.
- MATLAB files (version 7.3) made from them: a grid file with ``glat``, ``glon``, ``galt`` (m) as flat lists, and one file per time,
  ``YYYYMMDD_SSSSS.ffffff.mat``, with the electron density ``nsall`` as a flat list, in which points were left out.

Method
------
GEMINI works in the coordinates of a tilted dipole, or in "Cartesian" ones, where the axes are height, magnetic latitude and magnetic
longitude (both defined in pygemini, ``gemini3d/coord.py`` and ``gemini3d/grid/``). Every point then lies on a line along
which only one coordinate changes, and the lines form a regular lattice in the other two. The logarithm of the density is interpolated
linearly along the four lines around a point and then between them. This also holds for the files with points left out. The magnetic
pole of the grid is found from the grid itself, and a grid that is neither of the two kinds raises.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from ...contracts import FloatArray
from ...errors import DataError
from ...optional import optional_import
from ...tools.geo import unit_vector
from ...tools.interp import interp_in_groups
from .common import ModelGrid, as_paths, finished, joined, utc_from

_RE_KM = 6370.0  # GEMINI's Earth radius (gemini3d/coord.py)
_POLE_GUESS_DEG = (79.0, 289.0)  # GEMINI's first dipole pole; newer versions follow the IGRF
_SAME = 1.0e-5  # rounding of the single-precision files, in units of the coordinates below
_ELECTRONS = -1


@dataclass(frozen=True)
class _Lines:
    """The model grid as lines on a lattice ``(a, b)``, and the coordinate ``s`` along them."""

    kind: str
    pole: FloatArray
    middle_rad: float
    """Magnetic longitude of the middle of the grid."""
    a: FloatArray
    b: FloatArray
    line: npt.NDArray[np.intp]
    s: FloatArray
    order: npt.NDArray[np.intp]
    """Order of the file's points that sorts them by line and then by ``s``."""


def read_gemini(
    files: str | Path | Sequence[str | Path],
    grid_file: str | Path,
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    alt_km: npt.ArrayLike,
) -> ModelGrid:
    """Read GEMINI output and interpolate it to a geographic grid.

    Parameters
    ----------
    files
        One or more output files, one time each.
    grid_file
        ``simgrid.h5``, or the MATLAB grid file.
    lat_deg, lon_deg, alt_km
        Axes of the grid wanted. Points outside the model domain become NaN; `ModelGrid.region` cuts them off.
    """
    lat, lon, alt = (np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km))
    lines = _read_lines(Path(grid_file))
    lat3, lon3, alt3 = np.meshgrid(lat, lon, alt, indexing="ij")
    target = _coordinates(lines.kind, lines.pole, lat3, lon3, alt3, lines.middle_rad)
    grids = []
    for path in as_paths(files, "GEMINI"):
        start, fields = _read_fields(path, len(lines.s))
        ne = np.exp(_to_points(lines, np.log(np.maximum(fields["ne_m3"], 1.0)), target))[None]
        te = _to_points(lines, fields["te_k"], target)[None] if "te_k" in fields else None
        grids.append(ModelGrid("GEMINI", start, np.zeros(1), lat, lon, alt, ne, te_k=te, meta={"file": str(path)}))
    return finished(joined(grids))


def _open(path: Path) -> Any:
    try:
        return optional_import("h5py", "models").File(path, "r")
    except OSError as e:
        raise DataError(f"cannot read {path} as an HDF5 file: {e}") from e


def _need(f: Any, path: Path, *names: str) -> None:
    if missing := [n for n in names if n not in f]:
        raise DataError(
            f"{path.name} has no {', '.join(missing)}: not the GEMINI file expected. It holds {', '.join(list(f)[:20])}"
        )


def _read_fields(path: Path, size: int) -> tuple[dt.datetime, dict[str, FloatArray]]:
    with _open(path) as f:
        _need(f, path, "nsall")
        native = f["nsall"].ndim == 4  # noqa: PLR2004 (species, x3, x2, x1)
        pick = _ELECTRONS if native else slice(None)
        fields = {"ne_m3": np.asarray(f["nsall"][pick], dtype=float).ravel()}
        if native and "Tsall" in f:
            fields["te_k"] = np.asarray(f["Tsall"][pick], dtype=float).ravel()
        if "time/ymd" in f and "time/UThour" in f:
            day = utc_from(f["time/ymd"][:])
            start = day + dt.timedelta(milliseconds=round(float(f["time/UThour"][()]) * 3.6e6))
        else:
            start = _time_in_name(path)
    if fields["ne_m3"].size != size:
        raise DataError(f"{path.name} has {fields['ne_m3'].size} points and the grid file {size}: they do not belong together")
    return start, fields


def _time_in_name(path: Path) -> dt.datetime:
    try:
        day, seconds = path.name.split("_")[:2]
        return dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(
            seconds=float(".".join(seconds.split(".")[:2]).removesuffix(".mat"))
        )
    except ValueError as e:
        raise DataError(f"{path.name} holds no time, and its name is not YYYYMMDD_SSSSS.ffffff") from e


def _read_lines(path: Path) -> _Lines:
    with _open(path) as f:
        height = "alt" if "alt" in f else "galt"
        _need(f, path, "glat", "glon", height)
        shape = f["glat"].shape
        lat, lon, alt = (np.asarray(f[n][...], dtype=float).ravel() for n in ("glat", "glon", height))
        theta = np.asarray(f["theta"][...], dtype=float).ravel() if "theta" in f else None
    alt /= 1000.0
    if theta is None:
        kind, pole = "dipole", _pole_from_lines(lat, lon, alt)
    else:
        kind, pole = _kind(theta.reshape(shape)), _pole_from_theta(lat, lon, theta)
    s, a, b = _coordinates(kind, pole, lat, lon, alt)
    return _on_lattice(path, kind, pole, s, a, b)


def _kind(theta: FloatArray) -> str:
    """Along the lines of a Cartesian grid (last axis of the file) the magnetic colatitude does not change."""
    return "cartesian" if np.allclose(theta, theta[..., :1], rtol=0.0, atol=_SAME) else "dipole"


def _coordinates(
    kind: str, pole: FloatArray, lat: FloatArray, lon: FloatArray, alt: FloatArray, middle_rad: float | None = None
) -> tuple[FloatArray, ...]:
    """Coordinate along the lines, and the two that are constant on a line (the one that varies slowest in the files first)."""
    v = unit_vector(lat, lon)
    south = np.cross([0.0, 0.0, 1.0], pole)
    east = south / np.linalg.norm(south)
    cos = v @ pole
    phi = np.arctan2(v @ east, v @ np.cross(east, pole))
    middle = phi.flat[phi.size // 2] if middle_rad is None else middle_rad
    phi = middle + np.mod(phi - middle + np.pi, 2.0 * np.pi) - np.pi
    r = (_RE_KM + alt) / _RE_KM
    if kind == "cartesian":
        return alt, np.arccos(cos), phi
    return cos / r**2, phi, r / (1.0 - cos**2)


def _pole_from_theta(lat: FloatArray, lon: FloatArray, theta: FloatArray) -> FloatArray:
    """The magnetic colatitude of every point is known: its cosine is linear in the pole vector."""
    step = max(1, len(lat) // 20000)
    pole, *_ = np.linalg.lstsq(unit_vector(lat[::step], lon[::step]), np.cos(theta[::step]), rcond=None)
    return np.asarray(pole / np.linalg.norm(pole))


def _pole_from_lines(lat: FloatArray, lon: FloatArray, alt: FloatArray, points: int = 4000) -> FloatArray:
    """The pole for which the first lines of the file are field lines of a dipole."""
    lat, lon, alt = lat[:points], lon[:points], alt[:points]
    turns = np.flatnonzero(np.abs(np.diff(alt)) > 5.0 * np.median(np.abs(np.diff(alt)))) + 1
    line = np.zeros(len(lat), dtype=int)
    line[turns] = 1
    line = np.cumsum(line)
    count = np.bincount(line)

    def spread(p: FloatArray) -> FloatArray:
        _, phi, shell = _coordinates("dipole", unit_vector(p[0], p[1]), lat, lon, alt)
        return np.concatenate([x - (np.bincount(line, x) / count)[line] for x in (phi, shell)])

    fit = least_squares(spread, _POLE_GUESS_DEG)
    if np.abs(fit.fun).max() > _SAME:
        raise DataError(f"the grid points are not on dipole field lines (off by {np.abs(fit.fun).max():.2g})")
    return unit_vector(fit.x[0], fit.x[1])


def _on_lattice(path: Path, kind: str, pole: FloatArray, s: FloatArray, a: FloatArray, b: FloatArray) -> _Lines:
    """Number the lines, and check that they form a lattice."""
    new = np.r_[True, (np.abs(np.diff(a)) > _SAME) | (np.abs(np.diff(b)) > _SAME)]
    first = np.flatnonzero(new)
    a1, b1 = a[first], b[first]
    rows = np.r_[True, np.abs(np.diff(a1)) > _SAME]
    n_a = int(rows.sum())
    n_b = len(first) // n_a
    regular = len(first) == n_a * n_b and np.allclose(b1.reshape(n_a, -1), b1[:n_b], rtol=0.0, atol=2.0 * _SAME)
    if not regular or min(n_a, n_b) < 2:  # noqa: PLR2004
        raise DataError(f"{path.name}: the points do not form a {kind} grid")
    line = np.cumsum(new) - 1
    ia, ib = np.argsort(a1[::n_b]), np.argsort(b1[:n_b])
    rank = np.empty((n_a, n_b), dtype=np.intp)
    rank[np.ix_(ia, ib)] = np.arange(n_a * n_b).reshape(n_a, n_b)
    line = rank.ravel()[line]
    order = np.lexsort((s, line))
    a_axis, b_axis = a1[::n_b][ia], b1[:n_b][ib]
    phi = b_axis if kind == "cartesian" else a_axis
    return _Lines(kind, pole, 0.5 * float(phi[0] + phi[-1]), a_axis, b_axis, line[order], s[order], order)


def _to_points(lines: _Lines, values: FloatArray, target: tuple[FloatArray, ...]) -> FloatArray:
    """Interpolate along the four lines around each point, and then between them."""
    s, a, b = (np.asarray(t).ravel() for t in target)
    i, u = _bracket(lines.a, a)
    j, v = _bracket(lines.b, b)
    out = np.zeros(s.shape)
    sorted_values = values[lines.order]
    for di, wa in ((0, 1.0 - u), (1, u)):
        for dj, wb in ((0, 1.0 - v), (1, v)):
            line = (i + di) * len(lines.b) + j + dj
            out += wa * wb * interp_in_groups(lines.line, lines.s, sorted_values, line, s)
    outside = (u < 0.0) | (u > 1.0) | (v < 0.0) | (v > 1.0)
    return np.where(outside, np.nan, out).reshape(target[0].shape)


def _bracket(axis: FloatArray, x: FloatArray) -> tuple[npt.NDArray[np.intp], FloatArray]:
    i = np.clip(np.searchsorted(axis, x, side="right") - 1, 0, len(axis) - 2)
    return i, (x - axis[i]) / (axis[i + 1] - axis[i])


__all__ = ["read_gemini"]
