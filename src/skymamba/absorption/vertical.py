# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Absorption of a wave that goes straight up, to its reflection height and back, or right through the ionosphere.

**What is integrated.** The loss of the wave, one way,

.. math:: A = 8.686\, \frac{\omega}{c} \int_0^{h_1} |\mathrm{Im}\, n(h)|\, dh + B ,

with n the complex index for the wave normal along the vertical. h1 is ``top_km``, or the reflection height if that is lower:
the height where the index *without collisions* is zero (O: X = 1; X above the gyrofrequency: X = 1 - Y; X below it: X = 1 + Y;
Budden 1985, The Propagation of Radio Waves, ch. 4 and 13). Near h1 Im(n) grows as 1/sqrt(h1 - h). The variable t = sqrt(h1 - h)
removes this, so no part of the path is left out.

**B, the part beyond h1**, belongs to a reflected wave only. With collisions the index is zero at a complex height, and the
phase integral goes on from h1 to there (`skymamba.absorption._turning`). B is in ``total_db`` and in ``deviative_db``, and
alone in ``beyond_reflection_db``. Its part of the total is

- sqrt(Z/2) in a layer whose density grows linearly (no field, Z = nu/omega at h1): 3 % at 3 MHz in the E region, 0.4 % in the F
  region;
- more close to the critical frequency: 5 % instead of 3.9 % for Z = 3e-3 and (f/fc)^2 = 0.9;
- much more for the O wave at a steep dip, where n^2 falls to zero within a small distance: 8 % for Z = 2e-3 and a dip of 70
  degrees.

**How good it is.** Against full-wave solutions for Chapman layers at 3 MHz (``tests/physics/test_absorption_turning.py``):

- without a field, scale height 2 km or more: within 2e-5, and 2e-4 at (f/fc)^2 = 0.9, for Z up to 0.03;
- scale height 0.5 km, five wavelengths: 2e-4, and 1.8e-3 at (f/fc)^2 = 0.9, for Z up to 0.1. This is the error of the ray
  picture. It grows in thinner layers and nearer to the critical frequency, where part of the wave tunnels through, and nothing
  warns of it;
- O and X in a field at dips of 20 and 70 degrees: within 5e-4.

**O at steep dips.** Where the field is close to vertical, part of the O wave leaks into the Z mode at X = 1 and the echo is
weaker than any ray value. T, the part of the amplitude lost there, follows from the angle, the gyrofrequency and the density
scale (`skymamba.absorption._turning`). Above ``turning_point.warn_transmission`` an `AccuracyWarning` is given; above
``turning_point.max_transmission`` the loss is NaN. For a Chapman layer of 10 km scale at 3 MHz the first is passed at a dip of
about 78 degrees and the second between 82 and 83. Exactly along the field the O wave passes X = 1 whole and is reflected at X = 1 + Y,
which is what is calculated then. The X wave below the gyrofrequency passes the same place, and is not checked.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple
from warnings import warn

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S
from ..contracts import FloatArray, Medium, MediumState, Mode, thin_layers
from ..errors import AccuracyWarning, InputError, ValidityWarning
from ..parameters import ParameterSet, default_parameters
from ..units import gyrofrequency_hz, plasma_frequency_hz
from ._loss import Model, NeutralShare, Plasma, db_per_km_and_index, root
from ._quadrature import IntArray, Tolerance, integrate, positive
from ._turning import beyond_reflection, largest_leak_db, window_transmission

_ALONG = 1e-9  # sine of the angle to the field below which the wave goes exactly along it
_PEAK_ROUNDS = 12  # each looks at 9 heights and keeps a quarter of the range: 0.5 km / 4^12 is rounding
_BISECTIONS = 50
_COLUMNS_AT_ONCE = 256  # limits the memory of a map
_SLOPE_STEP_KM = 1e-3
_UP = np.array([0.0, 0.0, 1.0])
_SCAN_PER_SCALE = 0.5  # contracts.ThinLayer: look at least every half scale
_PANEL_PER_SCALE = 2.0  # 15 samples in a panel are never more than 0.14 of it apart


@dataclass(frozen=True)
class VerticalAbsorption:
    """Absorption at vertical incidence; every array has one value per frequency, in positive decibels."""

    freq_hz: FloatArray
    total_db: FloatArray
    """One way, or up and down with ``two_way``; ``beyond_reflection_db`` included. NaN: no echo (and no ``top_km``),
    outside the medium, plasma on the ground that lets no wave out (``reflection_km`` is 0), a gyroresonance on the way, or an O
    wave that leaks into the Z mode (the module says when)."""
    deviative_db: FloatArray
    """Part collected where Re(n) is below ``meta["deviative_n_max"]``."""
    non_deviative_db: FloatArray
    beyond_reflection_db: FloatArray
    """Part of ``total_db`` collected beyond the real reflection height (see the module); 0 for a wave that is not reflected."""
    reflection_km: FloatArray
    """Height of reflection without collisions; NaN if the wave goes through."""
    mode: Mode
    two_way: bool
    meta: Mapping[str, Any] = field(default_factory=dict)


class Columns(NamedTuple):
    """Result for a batch of columns, one way."""

    total_db: FloatArray
    deviative_db: FloatArray
    beyond_db: FloatArray
    reflection_km: FloatArray


@dataclass(frozen=True)
class _Settings:
    scan_step_km: float
    panel_km: float
    top_km: float
    needs_echo: bool
    deviative_n_max: float
    tol: Tolerance
    warn_transmission: float
    max_transmission: float
    max_beyond_error: float
    turning: bool = True
    """False: only which waves are reflected and the loss of those that are not."""

    @classmethod
    def read(cls, params: ParameterSet, top_km: float | None) -> _Settings:
        top = positive(params, "vertical_absorption.scan_top_km") if top_km is None else float(top_km)
        if not (np.isfinite(top) and top > 0):
            raise InputError(f"top_km must be positive, got {top_km}")
        step, panel = (positive(params, f"vertical_absorption.{n}") for n in ("scan_step_km", "panel_km"))
        return cls(
            step,
            panel,
            top,
            needs_echo=top_km is None,
            deviative_n_max=params.number("absorption.deviative_n_max"),
            tol=Tolerance.read(params),
            warn_transmission=positive(params, "turning_point.warn_transmission"),
            max_transmission=positive(params, "turning_point.max_transmission"),
            max_beyond_error=positive(params, "turning_point.max_beyond_error"),
        )


class _Column:
    """A batch of columns: one frequency at one site each."""

    def __init__(
        self, medium: Medium, plasma: Plasma, freq_hz: FloatArray, site: tuple[FloatArray, FloatArray], time_s: float
    ) -> None:
        self.medium, self.plasma, self.time_s = medium, plasma, time_s
        self.freq_hz, (self.lat, self.lon) = freq_hz, site

    def state(self, column: IntArray, alt_km: FloatArray) -> MediumState:
        """Medium at heights (columns, points)."""
        shape = (-1,) + (1,) * (alt_km.ndim - 1)
        return self.medium.state(self.lat[column].reshape(shape), self.lon[column].reshape(shape), alt_km, self.time_s)

    def index_squared(self, column: IntArray, alt_km: FloatArray) -> npt.NDArray[np.complex128]:
        """Complex n^2 at heights (columns, points)."""
        lat, lon, alt = np.broadcast_arrays(self.lat[column][:, None], self.lon[column][:, None], alt_km)
        state = self.state(column, alt_km)
        return self.plasma.index_squared(self.freq_hz[column][:, None], state, _UP, (lat, lon, alt))

    def cutoff_hz(self, column: IntArray, alt_km: FloatArray) -> FloatArray:
        """Frequency that would turn at each height; it depends on the wave frequency only through the side of the gyrofrequency."""
        state = self.state(column, alt_km)
        fp = plasma_frequency_hz(state.ne_m3)
        if self.plasma.mode is Mode.ISOTROPIC:
            return fp
        b, theta = self.plasma.field(state, _UP)
        half, along = 0.5 * gyrofrequency_hz(b), np.sin(np.radians(theta)) < _ALONG
        fx, fz = np.hypot(fp, half) + half, np.hypot(fp, half) - half
        if self.plasma.mode is Mode.O:
            return np.where(along & (b > 0), fz, fp)
        above = self.freq_hz[column].reshape((-1,) + (1,) * (alt_km.ndim - 1)) > 2.0 * half
        return np.where(above, np.where(fp > 0, fx, 0.0), np.where(along, 0.0, fz))


def _heights(medium: Medium, top_km: float, step_km: float, per_scale: float) -> FloatArray:
    """Heights from 0 to ``top_km``, no further apart than ``step_km``, or ``per_scale`` scales in a declared thin layer."""
    parts = [np.linspace(0.0, top_km, int(np.ceil(top_km / step_km)) + 1)]
    for layer in thin_layers(medium):
        bottom, top, step = max(layer.bottom_km, 0.0), min(layer.top_km, top_km), per_scale * layer.scale_km
        if top > bottom:
            parts.append(np.linspace(bottom, top, int(np.ceil((top - bottom) / step)) + 1 if step < step_km else 2))
    return np.unique(np.concatenate(parts))


def _with_peaks(c: _Column, alt: FloatArray, cutoff: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Add the exact peak of every layer to the scanned heights, so that a frequency just below a critical one finds its echo."""
    peak = (cutoff[:, 1:-1] > cutoff[:, :-2]) & (cutoff[:, 1:-1] >= cutoff[:, 2:])
    column, i = np.nonzero(peak)
    alts = np.tile(alt, (len(cutoff), 1))
    if not column.size:
        return alts, cutoff
    centre, width = alt[i + 1], np.maximum(alt[i + 1] - alt[i], alt[i + 2] - alt[i + 1])
    for _ in range(_PEAK_ROUNDS):
        try_km = centre[:, None] + width[:, None] * np.linspace(-1.0, 1.0, 9)
        best = np.argmax(np.nan_to_num(c.cutoff_hz(column, try_km), nan=-1.0), axis=1)
        centre, width = try_km[np.arange(column.size), best], 0.25 * width
    rank = np.concatenate([np.arange(n) for n in np.bincount(column, minlength=len(cutoff))])
    more = np.full((len(cutoff), int(np.max(rank)) + 1), alt[-1])
    more[column, rank] = centre
    more_cutoff = np.repeat(cutoff[:, -1:], more.shape[1], axis=1)
    more_cutoff[column, rank] = c.cutoff_hz(column, centre)
    alts, cutoff = np.hstack([alts, more]), np.hstack([cutoff, more_cutoff])
    order = np.argsort(alts, axis=1, kind="stable")
    return np.take_along_axis(alts, order, 1), np.take_along_axis(cutoff, order, 1)


def _reflection_km(c: _Column, cfg: _Settings) -> tuple[FloatArray, FloatArray]:
    """Reflection height (NaN if there is none below the top or the end of the medium) and the height the column reaches."""
    n = c.freq_hz.size
    every = np.arange(n)
    alt = _heights(c.medium, cfg.top_km, cfg.scan_step_km, _SCAN_PER_SCALE)
    alts, cutoff = _with_peaks(c, alt, c.cutoff_hz(every, np.tile(alt, (n, 1))))
    turned, outside = cutoff >= c.freq_hz[:, None], ~np.isfinite(cutoff)
    stop = turned | outside
    first = np.where(stop.any(axis=1), stop.argmax(axis=1), stop.shape[1])
    found = np.flatnonzero(
        (first < stop.shape[1]) & np.take_along_axis(turned, np.minimum(first, stop.shape[1] - 1)[:, None], 1)[:, 0]
    )
    out = np.full(n, np.nan)
    hi = alts[found, first[found]]
    lo = alts[found, np.maximum(first[found] - 1, 0)]
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        above = c.cutoff_hz(found, mid) >= c.freq_hz[found]
        lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
    out[found] = lo
    through = (first == stop.shape[1]) & (not cfg.needs_echo)
    return out, np.where(through, cfg.top_km, out)


def _refuse_gyroresonance(c: _Column, end_km: FloatArray, cfg: _Settings) -> FloatArray:
    """X mode only: NaN for a column where the gyrofrequency equals the wave frequency inside the plasma."""
    ok = np.flatnonzero(np.isfinite(end_km))
    if c.plasma.mode is not Mode.X or not ok.size:
        return end_km
    part = np.linspace(0.0, 1.0, int(np.ceil(cfg.top_km / cfg.scan_step_km)) + 1)
    # a wave that meets the resonance seems to be reflected there, so the point just above the end is looked at too
    s = c.state(ok, np.hstack([end_km[ok][:, None] * part, end_km[ok][:, None] + _SLOPE_STEP_KM]))
    b, _ = c.plasma.field(s, _UP)
    side = np.where(s.ne_m3 > 0, np.sign(gyrofrequency_hz(b) - c.freq_hz[ok][:, None]), 0.0)
    met = ((side > 0).any(axis=1) & (side < 0).any(axis=1)) | ((side == 0) & (s.ne_m3 > 0)).any(axis=1)
    if met.any():
        warn("the X wave meets its gyroresonance inside the plasma: no absorption is given there", ValidityWarning, stacklevel=5)
    out = end_km.copy()
    out[ok[met]] = np.nan
    return out


def _integral(c: _Column, end_km: FloatArray, cfg: _Settings) -> FloatArray:
    """Total and deviative loss from the ground to ``end_km``."""
    ok = np.flatnonzero(np.isfinite(end_km) & (end_km > 0))
    edges = _heights(c.medium, cfg.top_km, cfg.panel_km, _PANEL_PER_SCALE)
    count = np.searchsorted(edges, end_km[ok])  # panels that start below the end of each column
    owner = np.repeat(np.arange(ok.size), count)
    k = np.arange(owner.size) - np.repeat(np.cumsum(count) - count, count)
    end = end_km[ok][owner]
    near, far = (np.sqrt(np.maximum(end - edges[np.minimum(k + i, edges.size - 1)], 0.0)) for i in (1, 0))
    scale = db_per_km_and_index(c.freq_hz)

    def rate(t: FloatArray, panel: IntArray) -> FloatArray:
        column = ok[owner[panel]]
        n = root(c.index_squared(column, np.maximum(end_km[column][:, None] - t * t, 0.0)))
        loss = scale[column][:, None] * -n.imag * 2.0 * t
        return np.stack([loss, loss * (n.real < cfg.deviative_n_max)], axis=-1)

    panels, converged = integrate(rate, near, far, owner, cfg.tol, checked=2)
    if not converged:
        warn("an absorption integral did not reach absorption.rel_tol", AccuracyWarning, stacklevel=5)
    out = np.where(np.isfinite(end_km), 0.0, np.nan)[:, None] * np.ones(2)
    for i in range(2):
        out[ok, i] = np.bincount(owner, panels[:, i], ok.size)
    return out


def _turn(c: _Column, reflection_km: FloatArray, cfg: _Settings) -> FloatArray:
    """Loss beyond the real reflection height, one way; NaN where a ray has no meaningful loss."""
    out = np.where(np.isfinite(reflection_km), 0.0, np.nan)
    ok = np.flatnonzero(reflection_km > 0)
    if not ok.size:
        return out
    leak = _leak(c, ok, reflection_km[ok]) if c.plasma.mode is Mode.O else np.zeros(ok.size)
    some = leak[(leak > cfg.warn_transmission) & (leak <= cfg.max_transmission)]
    if some.size:
        most = largest_leak_db(float(np.max(some)))
        text = f"the field is steep: the O wave leaks into the Z mode, and its echo is weaker by up to {most:.2g} dB"
        warn(text, AccuracyWarning, stacklevel=5)
    if (leak > cfg.max_transmission).any():
        warn(
            "the field is so steep that much of the O wave goes into the Z mode: no absorption is given",
            AccuracyWarning,
            stacklevel=5,
        )
    good = leak <= cfg.max_transmission
    ok = ok[good]
    beyond, error = beyond_reflection(lambda h: c.index_squared(ok, h), reflection_km[ok])
    scale = db_per_km_and_index(c.freq_hz[ok])
    out[reflection_km > 0] = np.nan
    out[ok] = scale * beyond
    return _judged(out, ok, scale * error, cfg)


def _judged(beyond_db: FloatArray, ok: IntArray, error_db: FloatArray, cfg: _Settings) -> FloatArray:
    """Drop a continuation to complex heights that did not work."""
    bad = ~(error_db <= cfg.max_beyond_error * np.abs(beyond_db[ok]) + cfg.tol.abs_tol_db)
    if bad.any():
        warn("the loss at the turning point could not be found: no absorption is given", AccuracyWarning, stacklevel=6)
        beyond_db[ok[bad]] = np.nan
    return beyond_db


def _leak(c: _Column, column: IntArray, height_km: FloatArray) -> FloatArray:
    """Part of the amplitude of the O wave that goes into the Z mode; 0 where it is exactly along the field and turns at X = 1 + Y."""
    s = c.state(column, height_km[:, None] + np.array([0.0, -_SLOPE_STEP_KM]))
    b, theta = c.plasma.field(s, _UP)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_km = np.abs(s.ne_m3[:, 0] / ((s.ne_m3[:, 0] - s.ne_m3[:, 1]) / _SLOPE_STEP_KM))
        phase = 2.0 * np.pi * c.freq_hz[column] / C_KM_S * scale_km
    along = np.sin(np.radians(theta[:, 0])) < _ALONG
    return np.where(along, 0.0, window_transmission(gyrofrequency_hz(b[:, 0]) / c.freq_hz[column], theta[:, 0], phase))


def columns(
    medium: Medium, plasma: Plasma, freq_hz: FloatArray, site: tuple[FloatArray, FloatArray], cfg: _Settings, time_s: float
) -> Columns:
    """One-way absorption of any number of columns, each with its own frequency and place."""
    parts = []
    for start in range(0, freq_hz.size, _COLUMNS_AT_ONCE):
        part = slice(start, start + _COLUMNS_AT_ONCE)
        c = _Column(medium, plasma, freq_hz[part], (site[0][part], site[1][part]), time_s)
        reflection, end = _reflection_km(c, cfg)
        end = _refuse_gyroresonance(c, end, cfg)
        reflection = np.where(np.isfinite(end), reflection, np.nan)
        loss = _integral(c, end, cfg)
        loss[reflection == 0] = np.nan  # no wave leaves the ground
        turned = _turn(c, reflection, cfg) if cfg.turning else np.zeros(end.size)
        beyond = np.where(np.isfinite(end) & np.isnan(reflection), 0.0, turned)
        parts.append(Columns(loss[:, 0] + beyond, loss[:, 1] + beyond, beyond, reflection))
    return Columns(*(np.concatenate(x) for x in zip(*parts, strict=True)))


def checked_place(lat_deg: FloatArray, lon_deg: FloatArray, time_s: float) -> None:
    """Refuse a place that is not on Earth, or no time."""
    if not (np.isfinite(lat_deg) & (np.abs(lat_deg) <= 90.0)).all():  # noqa: PLR2004 - a latitude
        raise InputError("latitudes must be between -90 and 90 degrees")
    if not (np.isfinite(lon_deg).all() and np.isfinite(time_s)):
        raise InputError("longitudes and time_s must be finite")


def frequencies(freqs_hz: npt.ArrayLike) -> FloatArray:
    """Return a flat array of positive frequencies."""
    f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    if f.ndim != 1 or not f.size or not (np.isfinite(f) & (f > 0)).all():
        raise InputError("frequencies must be positive, in a one-dimensional array")
    return f


def vertical_absorption(
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode,
    model: Model = "appleton_hartree",
    neutral_share: NeutralShare | None = None,
    top_km: float | None = None,
    two_way: bool = False,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> VerticalAbsorption:
    """Absorption of a wave going straight up from the ground, for each frequency.

    Parameters
    ----------
    medium
        The ionosphere, with ``nu_hz`` (momentum transfer) and, for O and X, ``b_t``.
    freqs_hz
        Wave frequencies.
    lat_deg, lon_deg
        Place.
    mode
        O, X, or ISOTROPIC to ignore the magnetic field.
    model
        ``"appleton_hartree"`` or ``"sen_wyller"``. The second is the better one in the D region.
    neutral_share
        For Sen-Wyller: which part of ``nu_hz`` is with neutrals, 0 to 1 (None: ``absorption.neutral_share``, all of it). See
        `skymamba.absorption._loss`.
    top_km
        None: up to the reflection, and NaN for a wave that goes through. A height: up to there, as for a riometer, or up to
        the reflection
        if the wave is reflected below it (``reflection_km`` is then not NaN).
    two_way
        Multiply every loss by two: up and down again.
    time_s
        Time given to the medium.
    params
        Settings (None: the shipped ones).

    Returns
    -------
    VerticalAbsorption
        The module says what is integrated and where it is not accurate.
    """
    p = params or default_parameters()
    f, cfg = frequencies(freqs_hz), _Settings.read(p, top_km)
    plasma = Plasma.checked(mode, model, neutral_share, p)
    site = np.full(f.size, float(lat_deg)), np.full(f.size, float(lon_deg))
    checked_place(*site, time_s)
    c = columns(medium, plasma, f, site, cfg, time_s)
    k = 2.0 if two_way else 1.0
    meta = {
        "lat_deg": float(lat_deg),
        "lon_deg": float(lon_deg),
        "time_s": time_s,
        "top_km": top_km,
        "model": model,
        "deviative_n_max": cfg.deviative_n_max,
        "parameters": p.fingerprint(),
    }
    total, deviative = k * c.total_db, k * c.deviative_db
    return VerticalAbsorption(
        f, total, deviative, total - deviative, k * c.beyond_db, c.reflection_km, plasma.mode, two_way, meta
    )


__all__ = ["VerticalAbsorption", "vertical_absorption"]
