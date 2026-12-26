# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Land, sea and coastlines, for maps. No download and no map package is needed.

The outlines come from Natural Earth at a scale of 1:50 million (public domain) and are right to a few km. They are for drawing, not for
measuring. Ice shelves, such as the
Ross Ice Shelf, are sea. There are no borders between countries: give `skymamba.plots3d.plot_line` your own.
"""

from __future__ import annotations

import functools
from importlib.resources import as_file, files
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray
from . import geo

_ROWS_PER_DEG = 50  # latitudes at which outlines are cut: 2 km apart, near the error of the outlines


class _Outlines(NamedTuple):
    """Closed outlines, one after the other: ``points`` is (longitude, latitude), ``starts`` where each begins, and the end."""

    points: FloatArray
    starts: npt.NDArray[np.intp]


@functools.cache
def _outlines(kind: str) -> _Outlines:
    with as_file(files("skymamba") / "data" / "land_50m.npz") as path, np.load(path) as data:
        points = np.cumsum(data[f"{kind}_steps"], axis=1).T / float(data["steps_per_deg"])
        return _Outlines(points, np.concatenate([[0], np.cumsum(data[f"{kind}_counts"])]))


def coastlines() -> list[tuple[FloatArray, FloatArray]]:
    """Latitude and longitude of every outline of land and of the larger lakes. Each is closed."""
    lines = []
    for kind in ("land", "lakes"):
        points, starts = _outlines(kind)
        lines += [(points[a:b, 1], points[a:b, 0]) for a, b in pairwise(starts)]
    return lines


@functools.cache
def _edges() -> tuple[FloatArray, FloatArray]:
    """First and last point of every edge of every outline."""
    firsts, lasts = [], []
    for kind in ("land", "lakes"):
        points, starts = _outlines(kind)
        inner = np.setdiff1d(np.arange(points.shape[0] - 1), starts[1:-1] - 1)  # not from one outline to the next
        firsts.append(points[inner])
        lasts.append(points[inner + 1])
    return np.concatenate(firsts), np.concatenate(lasts)


def is_land(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Whether points are on land. Arguments broadcast. The larger lakes are water."""
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), geo.wrap_longitude_deg(lon_deg))
    # A point is inside if a line from it to the west crosses the outlines an odd number of times. All points near one latitude share a line
    row = np.floor((lat.ravel() + 90.0) * _ROWS_PER_DEG).astype(np.intp)
    rows, where = np.unique(row, return_inverse=True)
    y = (rows + 0.5) / _ROWS_PER_DEG - 90.0
    (x1, y1), (x2, y2) = (end.T for end in _edges())
    low, high = np.searchsorted(y, np.minimum(y1, y2), side="left"), np.searchsorted(y, np.maximum(y1, y2), side="left")
    edge = np.repeat(np.arange(x1.size), high - low)
    line = np.arange(edge.size) - np.repeat(np.cumsum(high - low) - (high - low), high - low) + low[edge]
    cut = x1[edge] + (y[line] - y1[edge]) / (y2[edge] - y1[edge]) * (x2[edge] - x1[edge])
    turn = 1000.0  # more than all longitudes, so that lines do not mix in one sorted list
    crossings = np.sort(line * turn + cut)
    west = np.searchsorted(crossings, where * turn + lon.ravel(), side="right") - np.searchsorted(
        crossings, where * turn - 0.5 * turn
    )
    return np.asarray(west % 2 == 1).reshape(lat.shape)
