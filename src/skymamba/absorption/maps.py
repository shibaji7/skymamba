# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical absorption on a grid of places, and the highest frequency that suffers a given loss.

Each place is a column of its own: `skymamba.absorption.vertical` says what is integrated. Nothing is drawn here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, Mode
from ..errors import ConfigError, ConvergenceError, InputError
from ..parameters import ParameterSet, default_parameters
from ._loss import Model, NeutralShare, Plasma
from ._quadrature import positive
from .vertical import _Settings, checked_place, columns, frequencies

_MAX_ROUNDS = 60  # 4 or 5 are normal
_SLOPE = -1.0  # the loss falls at least this fast with frequency, in the logarithms


@dataclass(frozen=True)
class AbsorptionMap:
    """Vertical absorption, positive dB, with the shape (frequencies, latitudes, longitudes)."""

    freq_hz: FloatArray
    lat_deg: FloatArray
    lon_deg: FloatArray
    total_db: FloatArray
    """NaN where there is no echo (and no ``top_km``), no medium, or no meaningful value (as in `VerticalAbsorption`)."""
    deviative_db: FloatArray
    beyond_reflection_db: FloatArray
    """Part of the other two collected beyond the real reflection height."""
    reflection_km: FloatArray
    """NaN where the wave goes through."""
    mode: Mode
    two_way: bool
    meta: Mapping[str, Any] = field(default_factory=dict)


def _axis(name: str, values: npt.ArrayLike) -> FloatArray:
    a = np.atleast_1d(np.asarray(values, dtype=float))
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise InputError(f"{name} must be finite, in a one-dimensional array")
    return a


def absorption_map(
    medium: Medium,
    freq_hz: npt.ArrayLike,
    lats: npt.ArrayLike,
    lons: npt.ArrayLike,
    *,
    mode: Mode,
    model: Model = "appleton_hartree",
    neutral_share: NeutralShare | None = None,
    top_km: float | None = None,
    two_way: bool = False,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> AbsorptionMap:
    """Vertical absorption at every latitude and longitude, for one or more frequencies (arguments as in `vertical_absorption`)."""
    p = params or default_parameters()
    f, lat, lon = frequencies(freq_hz), _axis("lats", lats), _axis("lons", lons)
    plasma, cfg = Plasma.checked(mode, model, neutral_share, p), _Settings.read(p, top_km)
    ff, la, lo = np.meshgrid(f, lat, lon, indexing="ij")
    checked_place(lat, lon, time_s)
    c = columns(medium, plasma, ff.ravel(), (la.ravel(), lo.ravel()), cfg, time_s)
    k = 2.0 if two_way else 1.0
    meta = {
        "time_s": time_s,
        "top_km": top_km,
        "model": model,
        "deviative_n_max": cfg.deviative_n_max,
        "parameters": p.fingerprint(),
    }
    total, deviative, beyond, height = (
        x.reshape(ff.shape) for x in (k * c.total_db, k * c.deviative_db, k * c.beyond_db, c.reflection_km)
    )
    return AbsorptionMap(f, lat, lon, total, deviative, beyond, height, plasma.mode, two_way, meta)


def highest_affected_frequency(
    medium: Medium,
    lats: npt.ArrayLike,
    lons: npt.ArrayLike,
    *,
    top_km: float,
    loss_db: float = 1.0,
    mode: Mode,
    model: Model = "appleton_hartree",
    neutral_share: NeutralShare | None = None,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> FloatArray:
    """Highest frequency, Hz, that loses at least ``loss_db`` one way between the ground and ``top_km``, straight up.

    A wave that is reflected below ``top_km`` counts as lost. Above the reflection the loss falls steadily with frequency, for
    O and X as long as the frequency is above the gyrofrequency; this is used to find the root. With ``top_km`` at the top of
    the D region (about 100 km) and 1 dB this is the
    quantity mapped as "highest affected frequency" by the D-RAP model of NOAA.

    Returns
    -------
    numpy.ndarray
        Shape (latitudes, longitudes). NaN where no frequency from ``highest_affected_frequency.min_hz`` to ``max_hz`` loses
        that much, or
        outside the medium; ``inf`` where ``max_hz`` still does.
    """
    p = params or default_parameters()
    if not (np.isfinite(loss_db) and loss_db > 0):
        raise InputError(f"loss_db must be positive, got {loss_db}")
    lat, lon = np.meshgrid(_axis("lats", lats), _axis("lons", lons), indexing="ij")
    checked_place(lat, lon, time_s)
    wanted, cfg = Plasma.checked(mode, model, neutral_share, p), replace(_Settings.read(p, top_km), turning=False)

    def solve(plasma: Plasma, start: FloatArray) -> FloatArray:
        def excess(place: npt.NDArray[np.int64], f: FloatArray) -> FloatArray:
            """Logarithm of loss over ``loss_db``: +inf for a reflected wave, NaN outside the medium."""
            c = columns(medium, plasma, f, (lat.ravel()[place], lon.ravel()[place]), cfg, time_s)
            with np.errstate(divide="ignore"):
                return np.where(np.isfinite(c.reflection_km), np.inf, np.log(c.total_db / loss_db))

        return _highest_root(excess, start, p)

    f = solve(replace(wanted, model="appleton_hartree"), np.full(lat.size, np.nan))
    if wanted.model != "appleton_hartree":  # five times slower: start from the answer of the other one
        f = solve(wanted, f)
    return f.reshape(lat.shape)


def _highest_root(
    excess: Callable[[npt.NDArray[np.int64], FloatArray], FloatArray], start_hz: FloatArray, params: ParameterSet
) -> FloatArray:
    """Frequency where ``excess``, which falls with frequency, passes zero: secant steps in the logarithms, kept in a bracket.

    ``start_hz`` is a first guess for each place, or anything not finite.
    """
    low, high, tol = (positive(params, f"highest_affected_frequency.{x}") for x in ("min_hz", "max_hz", "rel_tol"))
    if not high > low:
        raise ConfigError("highest_affected_frequency needs min_hz below max_hz")
    ends = np.log(low), np.log(high)
    out, todo = np.full(start_hz.size, np.nan), np.arange(start_hz.size)
    a, b = np.full(todo.size, ends[0]), np.full(todo.size, ends[1])
    x = np.where(np.isfinite(start_hz), np.log(np.where(np.isfinite(start_hz), start_hz, 1.0)), 0.5 * (ends[0] + ends[1]))
    x_before, g_before = np.full(todo.size, np.nan), np.full(todo.size, np.nan)
    for _ in range(_MAX_ROUNDS):
        g = excess(todo, np.exp(x))
        a, b = np.where(g >= 0, x, a), np.where(g < 0, x, b)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (g - g_before) / (x - x_before)
            slope = np.where(np.isfinite(slope) & (slope < _SLOPE), slope, 2.0 * _SLOPE)  # thin plasma: -2
            new = x - g / slope
        new = np.where(np.isfinite(new), new, 0.5 * (a + b))
        # a step beyond an end of the range looks at the end; one out of the bracket halves the bracket
        new = np.where((new >= ends[1]) & (b == ends[1]), ends[1], np.where((new <= ends[0]) & (a == ends[0]), ends[0], new))
        inside = ((new > a) & (new < b)) | ((new == ends[1]) & (g >= 0)) | ((new == ends[0]) & (g < 0))
        new = np.where(inside, new, 0.5 * (a + b))
        over, under = (x == ends[1]) & (g >= 0), (x == ends[0]) & (g < 0)
        found = np.isfinite(g) & (np.abs(new - x) < tol)
        jump = b - a < tol  # to total reflection
        done = np.isnan(g) | over | under | found | jump
        root = np.where(over, np.inf, np.where(under | np.isnan(g), np.nan, np.where(found, np.exp(new), np.exp(a))))
        out[todo[done]] = root[done]
        x_before, g_before = x, g
        todo, a, b, x, x_before, g_before = (v[~done] for v in (todo, a, b, new, x_before, g_before))
        if not todo.size:
            return out
    raise ConvergenceError("the highest affected frequency did not converge")


__all__ = ["AbsorptionMap", "absorption_map", "highest_affected_frequency"]
