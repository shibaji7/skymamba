# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Maximum usable frequency (MUF) of a path of one hop: from rays, and estimated by the secant law.

**From rays.** The MUF is the highest frequency with a ray that lands at the receiver. Every layer (E, Es, F) has a nearest and a farthest
landing point. As the frequency rises, the nearest one moves away from the transmitter. Usually the MUF is the frequency at which that of
one layer is at the receiver: the skip distance is then the length of the path, and the low and the high ray are one. On long paths the
lowest ray that is looked at can be the nearest one (``Limit.HORIZON``): the number then depends on ``sounding.min_elevation_deg``. A layer
whose rays all fall short of the receiver does not count, however high the frequency that it reflects.

The path can be open in several bands of frequency. The search scans in steps of ``muf.scan_ratio``, up to where the lowest ray goes
through every layer, and looks at each frequency for rays that land at the receiver, as the oblique ionogram does. Between two frequencies
where a layer stops landing short of the receiver it looks for a band in between. The result is the top of the highest band. A band that
opens and closes between two frequencies of the scan in any other way is missed. A ray closer to penetration than
``sounding.finest_step_deg`` does not count: in theory such rays land at any distance.

**The magnetic field** is ignored unless a ``mode`` is asked for. Then the rays are those of the O or the X wave in three dimensions
(`skymamba.raytrace.magnetoionic`), aimed so that they land on the great circle through both ends of the path. This part is experimental,
and takes several times longer. The X wave is not looked for below ``muf.lowest_x`` times the largest gyrofrequency along the path.

**The secant law** (Davies 1990, Ionospheric Radio, chapter 6, from memory) takes a vertical echo at the middle of the path. A wave at
frequency :math:`f_v` with the virtual height h' has an oblique counterpart

.. math:: f = k f_v \sec i, \qquad \tan i = \frac{\sin\theta}{1 + h'/R - \cos\theta}, \qquad \theta = \frac{D}{2R},

and the estimate is the largest f over all :math:`f_v`. For a flat Earth and a flat layer this is exact with k = 1 (theorems of Martyn and
of Breit and Tuve). The angle i is that at the virtual height above a round Earth, and k corrects for the bending of the layer,
:math:`k = 1 + (k_{3000} - 1) (D / 3000\,\mathrm{km})^2` with ``muf.curvature_at_3000_km``. **It is an estimate.**
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, Mode, RayPath
from ..errors import ConvergenceError, InputError
from ..parameters import ParameterSet, default_parameters
from ..raytrace.vertical import ionogram, layer_peaks
from ..tools import geo
from ..units import gyrofrequency_hz, plasma_frequency_hz
from ._common import positive, require_known, warn_once
from ._fan import (
    Asking,
    Fan,
    Found,
    Plane,
    Search,
    Shortest,
    at_the_end,
    first_elevations,
    land_at,
    root,
    shortest_landing,
    side_by_side,
)
from ._layers import Layer, layers_of
from .landing import Limit

_FIELD_KM = np.array([0.0, 100.0, 300.0])  # heights at which the largest gyrofrequency is looked for: it falls with height
_SITES = 9  # places along the path where the density is read for the highest frequency to try
_NEVER_KM = 1.0e5
_LOWEST = 0.1  # of the first guess: no path is open below
_DOWNWARDS = 3  # frequencies of O and X rays looked at together below the first guess
_EVENLY = np.arange(1, 7) / 7.0
_PARTS = np.arange(1, 8) / 8.0
_QUARTERS = np.arange(1, 4) / 4.0
_BESIDE = np.array([-0.03, -0.003, 0.003, 0.03])  # of the interval
_JUMP = 0.5  # the path closes with a jump if the misses on both sides come together by less than this while the interval shrinks
_CLOSE_BY = np.array([-0.4, 0.4])  # in tolerances
_BESIDE_STEPS = 2
_SAME_KM = (
    1.0  # the nearest landing point closes the path if it is this close to the receiver, or else the path closes with a jump
)
_CLOSE_KM = 50.0  # a path that misses by more, at the tolerance of the frequency, closes with a jump
_FINEST = 1e-10  # step of the search for a frequency, as a part of it
_NO_RAYS = Fan(np.zeros(0), np.zeros(0), np.zeros(0, dtype=object), np.zeros(0, dtype=object))


@dataclass(frozen=True)
class Muf:
    """Highest frequency that one hop carries over a path, with the ray that does it."""

    freq_hz: float
    """NaN if no frequency reaches the receiver."""
    distance_km: float
    layer: Layer | None
    """Layer in which the ray turns."""
    elevation_deg: float
    group_path_km: float
    limit: Limit | None
    """``merge``: low and high ray come together; ``horizon``: it is the lowest ray looked at; ``cut``: the ray at the receiver is the last
    of its branch, next to penetration or to another layer that hides the rest."""
    ray: RayPath | None
    """It lands at the receiver, within ``sounding.tol_km``."""


@dataclass(frozen=True)
class MufEstimate:
    """Estimate by the secant law, not by rays."""

    freq_hz: float
    """NaN if there is no echo above the middle of the path, or none that is seen from both ends."""
    distance_km: float
    layer: Layer | None
    vertical_freq_hz: float
    """Frequency of the vertical echo that gives the largest value."""
    virtual_height_km: float
    curvature_factor: float


def _highest_hz(plane: Plane, distance_km: float, min_elevation_deg: float) -> float:
    """Frequency above which the lowest ray goes through every layer: it turns where r n(r) = R cos(elevation) (Bouguer).

    The index of the O wave is never smaller than without the field, and that of the X wave never smaller than ``1 - X / (1 - Y)``.
    """
    lat, lon = geo.destination(plane.lat_deg, plane.lon_deg, plane.azimuth_deg, np.linspace(0.0, distance_km, _SITES))
    best = 0.0
    for la, lo in zip(lat.tolist(), lon.tolist(), strict=True):
        peaks = layer_peaks(plane.medium, lat_deg=la, lon_deg=lo, time_s=plane.time_s, params=plane.params)
        if peaks.alt_km.size:
            cos2 = (np.cos(np.radians(min_elevation_deg)) * RE_KM / (RE_KM + peaks.alt_km)) ** 2
            turns = peaks.critical_hz / np.sqrt(1.0 - cos2)
            if plane.mode is Mode.X:
                fb = _gyrofrequency_hz(plane, np.full(peaks.alt_km.size, la), np.full(peaks.alt_km.size, lo), peaks.alt_km)
                turns = 0.5 * (fb + np.sqrt(fb**2 + 4.0 * turns**2))
            best = max(best, float(np.max(turns)))
    return best


def _gyrofrequency_hz(plane: Plane, lat_deg: FloatArray, lon_deg: FloatArray, alt_km: FloatArray) -> FloatArray:
    b_t = plane.medium.state(lat_deg, lon_deg, alt_km, plane.time_s).b_t
    if b_t is None:
        raise InputError("O and X rays need the magnetic field: the medium gives none (b_t)")
    return np.asarray(gyrofrequency_hz(np.linalg.norm(b_t, axis=-1)))


def _lowest_hz(plane: Plane) -> float:
    """Lowest frequency to try: rays of the X wave end at the gyrofrequency. Zero for the others."""
    if plane.mode is not Mode.X:
        return 0.0
    assert plane.farthest_km is not None
    lat, lon = geo.destination(plane.lat_deg, plane.lon_deg, plane.azimuth_deg, np.linspace(0.0, plane.farthest_km, 2 * _SITES))
    places = np.broadcast_arrays(lat[:, None], lon[:, None], _FIELD_KM)
    return positive(plane.params, "muf.lowest_x") * float(np.nanmax(_gyrofrequency_hz(plane, *places)))


class _Look(NamedTuple):
    """What the rays of one frequency do."""

    found: list[Found]
    """Rays that land at the receiver."""
    short: frozenset[Layer]
    """Layers with rays that land short of it."""
    fan: Fan
    lowest_at_end: bool
    """The lowest ray is as close to penetration as the search can tell."""


def _look(distance_km: float, search: Search, layer: Layer | None) -> Asking[_Look]:
    """Look for rays that land at the receiver, which also finds the layers that show only in a narrow range of elevations."""
    found, fan, _ = yield from land_at((yield first_elevations(search)), distance_km, search)
    layers = [name for name in Layer if layer in {None, name}]
    short = frozenset(name for name in layers if (fan.only(name).distance_km < distance_km).any())
    known = [f for f in found if f.layer in layers and not (f.slope_km_deg > 0 and at_the_end(fan, f.elevation_deg, search))]
    return _Look(known, short, fan, at_the_end(fan, search.min_elevation_deg, search))


class _Reach:
    """How far the nearest landing point is beyond the receiver, for each frequency tried."""

    def __init__(
        self, plane: Plane, distance_km: float, search: Search, layer: Layer | None, wanted: Layer | None = None
    ) -> None:
        self.plane, self.distance_km, self.search, self.layer, self.wanted = plane, distance_km, search, layer, wanted
        self.known: dict[float, Shortest | None] = {}
        self.looks: dict[float, _Look] = {}

    def look(self, freqs_hz: Sequence[float]) -> None:
        """Trace what is needed for several frequencies together."""
        new = [f for f in dict.fromkeys(freqs_hz) if f not in self.known]
        searches = [(f, self._after_a_look()) for f in new]
        for f, (look, nearest) in zip(new, side_by_side(self.plane, searches, self.search.frequencies_at_once), strict=True):
            self.looks[f], self.known[f] = look, nearest

    def _after_a_look(self) -> Asking[tuple[_Look, Shortest | None]]:
        look = yield from _look(self.distance_km, self.search, self.wanted)
        nearest = yield from shortest_landing(self.search, self.layer, look.fan)
        return look._replace(fan=_NO_RAYS), nearest

    def start(self, fans: Mapping[float, Fan]) -> None:
        """Take fans that are traced already."""
        self.known.update(zip(fans, self._shortest(list(fans), list(fans.values())), strict=True))

    def _shortest(self, freqs_hz: Sequence[float], first: Sequence[Fan | FloatArray]) -> list[Shortest | None]:
        searches = [(f, shortest_landing(self.search, self.layer, start)) for f, start in zip(freqs_hz, first, strict=True)]
        return side_by_side(self.plane, searches, self.search.frequencies_at_once)

    def __call__(self, freq_hz: float) -> float:
        """Negative or zero if the receiver can be reached; `_NEVER_KM` if no ray lands."""
        self.look([freq_hz])
        s = self.known[freq_hz]
        return _NEVER_KM if s is None else s.distance_km - self.distance_km

    def guess(self, lo_hz: float, hi_hz: float) -> float | None:
        """Where the path closes between two known frequencies, from rays near those that land nearest at both.

        None if they do not turn in the same layer: the path then closes with a jump. The guess is not proof, because another part of the
        fan may land nearer in between.
        """
        a, b = self.known[lo_hz], self.known[hi_hz]
        if a is None or b is None or a.layer != b.layer:
            return None
        ends, step = sorted((a.elevation_deg, b.elevation_deg)), self.search.elevation_step_deg
        around = np.arange(ends[0] - _BESIDE_STEPS * step, ends[1] + (_BESIDE_STEPS + 0.5) * step, step)
        around = np.unique(np.clip(around, self.search.min_elevation_deg, 90.0))
        between = (lo_hz + (hi_hz - lo_hz) * _EVENLY).tolist()
        known = [a, *self._shortest(between, [around] * len(between)), b]
        if any(s is None for s in known):
            return None
        freqs, miss = np.array([lo_hz, *between, hi_hz]), np.array([s.distance_km - self.distance_km for s in known if s])
        k = int(np.flatnonzero(miss <= 0)[-1])  # the lowest frequency is open and the highest is not
        near = slice(max(k - 1, 0), k + 3)
        return root(freqs[near], miss[near], k - near.start)


def _closing(reach: _Reach, lo: float, hi: float, tol_hz: float) -> float:
    """Highest open frequency between an open and a closed one, known to ``tol_hz`` from full fans on either side of it.

    The guess is usually right, and two frequencies next to it then end the search. Otherwise a cubic through the misses says where to
    look, or the interval is cut into eight if the path closes with a jump.
    """
    guess, miss, step = reach.guess(lo, hi), {lo: reach(lo), hi: reach(hi)}, np.inf
    places = np.zeros(0) if guess is None else guess + tol_hz * _CLOSE_BY
    while hi - lo > tol_hz:
        inside = [f for f in places.tolist() if lo < f < hi]
        reach.look(inside)
        miss |= {f: reach(f) for f in inside}
        hi = min((f for f in inside if miss[f] > 0), default=hi)
        lo = max((f for f in inside if f < hi), default=lo)
        last, step = step, miss[hi] - miss[lo]
        if miss[hi] == _NEVER_KM or (last < _NEVER_KM and step > _JUMP * last):
            places = lo + (hi - lo) * _PARTS
            continue
        smooth = sorted(f for f, m in miss.items() if m != _NEVER_KM)
        near = smooth[max(smooth.index(lo) - 1, 0) : smooth.index(hi) + 2]
        at = root(np.array(near), np.array([miss[f] for f in near]), near.index(lo))
        places = np.unique(np.concatenate([at + tol_hz * _CLOSE_BY, at + (hi - lo) * _BESIDE, lo + (hi - lo) * _QUARTERS]))
    return lo


class _Usable:
    """The search for the highest frequency with a ray that lands at the receiver."""

    def __init__(self, plane: Plane, distance_km: float, search: Search, layer: Layer | None) -> None:
        self.plane, self.distance_km, self.search, self.layer = plane, distance_km, search, layer
        self.known: dict[float, _Look] = {}

    def look(self, freqs_hz: Sequence[float]) -> None:
        """Trace several frequencies together."""
        new = [f for f in freqs_hz if f not in self.known]
        searches = [(f, _look(self.distance_km, self.search, self.layer)) for f in new]
        self.known.update(zip(new, side_by_side(self.plane, searches, self.search.frequencies_at_once), strict=True))

    def highest(self, start_hz: float, top_hz: float, ratio: float, rel_tol: float, lowest_hz: float) -> Muf | None:
        """Scan from ``start_hz`` upwards, and below it if there is nothing; None if no frequency from ``lowest_hz`` on works."""
        start_hz = max(start_hz, lowest_hz)
        scan = [start_hz]
        while scan[-1] < top_hz:
            scan.append(scan[-1] * ratio)
        self.look(scan)
        while self.known[scan[-1]].short:  # the estimate of the top holds for a level layer
            scan.append(scan[-1] * ratio)
            self.look(scan[-1:])
        while True:
            for lo, hi in reversed(list(itertools.pairwise(scan))):
                best = self._between(lo, hi, rel_tol * lo)
                if best is not None:
                    return best
            if scan[0] <= max(start_hz * _LOWEST, lowest_hz):
                return None
            # the highest band ends the search, so O and X rays, which take long, are not traced far below it for nothing
            together = int(self.search.frequencies_at_once)
            together = together if self.plane.mode is Mode.ISOTROPIC else min(together, _DOWNWARDS)
            scan = [scan[0] / ratio**k for k in range(together, -1, -1)]
            scan = [lowest_hz, *(f for f in scan if f > lowest_hz)] if scan[0] < lowest_hz else scan
            self.known = {scan[-1]: self.known[scan[-1]]}  # fans are large
            self.look(scan)

    def _between(self, lo: float, hi: float, tol_hz: float) -> Muf | None:
        """The highest frequency that works from ``lo`` to ``hi``, at which nothing arrives."""
        ends = {f: self.known[f].fan for f in (lo, hi)}
        best: list[Muf] = []
        for layer in sorted(self.known[lo].short - self.known[hi].short):
            if best and layer not in self.known[best[-1].freq_hz].short:
                continue  # it closes at a lower frequency
            reach = _Reach(self.plane, self.distance_km, self.search, layer, self.layer)
            reach.start(ends)
            freq = self._closed(reach, lo, hi, tol_hz)
            nearest = reach.known[freq]
            assert nearest is not None
            self.known |= {f: look for f, look in reach.looks.items() if f not in self.known}
            if (ray := self._arriving(freq, nearest)) is not None:
                best.append(self._result(freq, layer, self._limit(nearest), ray))
        if best:
            return max(best, key=lambda m: m.freq_hz)
        open_hz = [f for f in self.known if lo <= f < hi and self.known[f].found]
        return self._cut(max(open_hz), hi, tol_hz) if open_hz else None

    def _closed(self, reach: _Reach, lo: float, hi: float, tol_hz: float) -> float:
        """Where a layer stops landing short: to ``tol_hz``, and closer if the ray that lands nearest does not yet land at the receiver."""
        freq, last = _closing(reach, lo, hi, tol_hz), 2.0 * _CLOSE_KM
        while self.search.tol_km < -reach(freq) < max(0.5 * last, _SAME_KM) and tol_hz > _FINEST * freq:
            tol_hz, last = 0.01 * tol_hz, -reach(freq)
            freq = _closing(reach, freq, min(f for f in reach.known if f > freq and reach(f) > 0), tol_hz)
        return freq

    def _limit(self, nearest: Shortest) -> Limit:
        if self.distance_km - nearest.distance_km > _SAME_KM:
            return Limit.CUT
        return Limit.HORIZON if nearest.at_edge else Limit.MERGE

    def _arriving(self, freq_hz: float, nearest: Shortest) -> tuple[float, RayPath] | None:
        """The ray that lands nearest if that is at the receiver, or else the one of its layer beside it."""
        if nearest.at_edge and self.known[freq_hz].lowest_at_end:
            return None
        if abs(float(self.plane.along_km([nearest.ray])[0]) - self.distance_km) <= self.search.tol_km:
            return nearest.elevation_deg, nearest.ray
        beside = [
            f for f in self.known[freq_hz].found if f.layer == nearest.layer
        ]  # the scan and `_Reach` looked at this frequency
        if not beside:
            return None
        f = min(beside, key=lambda f: abs(f.elevation_deg - nearest.elevation_deg))
        return f.elevation_deg, f.ray

    def _cut(self, lo: float, hi: float, tol_hz: float) -> Muf:
        """The highest frequency with a ray that arrives, where it is not the nearest one that closes the path."""
        while hi - lo > tol_hz:
            inside = (lo + (hi - lo) * _PARTS).tolist()
            self.look(inside)
            lo = max((f for f in inside if self.known[f].found), default=lo)
            hi = min((f for f in inside if f > lo), default=hi)
        last = self.known[lo].found[0]
        return self._result(lo, Layer(last.layer), Limit.CUT, (last.elevation_deg, last.ray))

    def _result(self, freq_hz: float, layer: Layer, limit: Limit, ray: tuple[float, RayPath]) -> Muf:
        miss = float(self.plane.along_km([ray[1]])[0]) - self.distance_km
        free = self.plane.mode is not Mode.ISOTROPIC
        beside = abs(self.plane.beside_km(ray[1])) if free else 0.0
        if not max(abs(miss), beside) <= self.search.tol_km or ray[1].freq_hz != freq_hz:
            raise ConvergenceError(
                f"the ray at {freq_hz:g} Hz lands {miss:g} km from the receiver, and {beside:g} km to its side"
            )
        elevation = ray[1].meta["elevation_deg"] if free else ray[0]
        return Muf(freq_hz, self.distance_km, layer, elevation, float(ray[1].group_path_km[-1]), limit, ray[1])


def muf(
    medium: Medium,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    rx_lat_deg: float,
    rx_lon_deg: float,
    layer: Layer | str | None = None,
    mode: Mode | str = Mode.ISOTROPIC,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> Muf:
    """Find the maximum usable frequency of one hop by tracing rays.

    Parameters
    ----------
    medium
        The ionosphere.
    tx_lat_deg, tx_lon_deg, rx_lat_deg, rx_lon_deg
        Ends of the path, on the ground.
    layer
        Count only rays that turn in this layer, ``"E"``, ``"Es"`` or ``"F"`` (None: the best of all).
    mode
        ``"isotropic"`` ignores the magnetic field. ``"O"`` or ``"X"`` takes the rays of that wave, and needs a medium with ``b_t``.
        Experimental.
    time_s
        Time given to the medium.
    params
        Settings ``muf.*`` and ``sounding.*`` (None: the shipped ones).

    Returns
    -------
    Muf
        With NaN and None if no ray reaches the receiver at any frequency: that is an answer, not an error.

    Raises
    ------
    GridError
        If the transmitter, the receiver or the time is outside a gridded medium.
    InputError
        If a mode is asked for and the medium has no magnetic field.
    ConvergenceError
        If the last ray cannot be aimed at the receiver, for example where a strong structure throws rays to the side.

    Warns
    -----
    AccuracyWarning
        If rays leave a gridded medium through a side: a higher frequency may work over a path that is not known.
    """
    p = default_parameters() if params is None else params
    ends = (tx_lat_deg, tx_lon_deg), (rx_lat_deg, rx_lon_deg)
    plane, distance = Plane.towards(medium, *ends, float(time_s), p, Mode(mode))
    search, rel_tol = Search.read(p), positive(p, "muf.rel_tol")
    ratio = positive(p, "muf.scan_ratio")
    none = Muf(np.nan, distance, None, np.nan, np.nan, None, None)
    top = _highest_hz(plane, distance, search.min_elevation_deg)
    if top == 0:
        return none
    guess = _secant_law(plane, distance, _curvature_factor(distance, p))
    start = min(guess.freq_hz, top) if np.isfinite(guess.freq_hz) else 0.5 * top
    with warn_once():
        usable = _Usable(plane, distance, search, None if layer is None else Layer(layer))
        found = usable.highest(start, top, ratio, rel_tol, _lowest_hz(plane))
    return none if found is None else found


def _secant(virtual_height_km: FloatArray, distance_km: float) -> FloatArray:
    """Secant of the angle of incidence at the virtual height; NaN where the ground hides it from the ends of the path."""
    theta = 0.5 * distance_km / RE_KM
    tan = np.sin(theta) / (1.0 + virtual_height_km / RE_KM - np.cos(theta))
    seen = np.arctan(tan) + theta < 0.5 * np.pi
    return np.where(seen, np.hypot(1.0, tan), np.nan)


def _curvature_factor(distance_km: float, params: ParameterSet) -> float:
    """Correction k of the secant law for the bending of the layer (see the top of this module)."""
    return 1.0 + (positive(params, "muf.curvature_at_3000_km") - 1.0) * (distance_km / 3000.0) ** 2


def _secant_law(plane: Plane, distance_km: float, factor: float) -> MufEstimate:
    """Largest ``factor f_v sec(i)`` over the vertical echoes above the middle of the path."""
    p = plane.params
    lat, lon = (float(v) for v in geo.destination(plane.lat_deg, plane.lon_deg, plane.azimuth_deg, 0.5 * distance_km))
    site = {"lat_deg": lat, "lon_deg": lon, "time_s": plane.time_s, "params": p}
    peaks = layer_peaks(plane.medium, **site)  # type: ignore[arg-type]
    none = MufEstimate(np.nan, distance_km, None, np.nan, np.nan, factor)
    if not peaks.critical_hz.size:
        return none
    n = int(positive(p, "muf.estimate_points"))
    ground = float(plasma_frequency_hz(plane.medium.state(lat, lon, 0.0, plane.time_s).ne_m3))
    lo, hi = ground, float(peaks.critical_hz[-1])
    best = none
    for _ in range(2):
        f = np.linspace(lo, hi, n + 2)[1:-1]
        gram = ionogram(plane.medium, f, modes=[Mode.ISOTROPIC], **site)  # type: ignore[arg-type]
        height = gram.virtual_height_km[0]
        value = factor * f * _secant(height, distance_km)
        if not np.isfinite(value).any():
            return none
        k = int(np.nanargmax(value))
        turned = gram.reflection_height_km[0][k : k + 1]
        layer = layers_of(plane.medium, np.array([lat]), np.array([lon]), turned, plane.time_s, p)[0]
        best = MufEstimate(float(value[k]), distance_km, layer, float(f[k]), float(height[k]), factor)
        lo, hi = float(f[k - 1]) if k > 0 else lo, float(f[k + 1]) if k + 1 < n else hi
    return best


def muf_estimate(
    medium: Medium,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    rx_lat_deg: float,
    rx_lon_deg: float,
    curvature_factor: float | None = None,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> MufEstimate:
    """Estimate the maximum usable frequency by the secant law, from vertical echoes at the middle of the path.

    Much faster than `muf`, and only an estimate. Arguments as in `muf`, and

    Parameters
    ----------
    curvature_factor
        The factor k at the top of this module (None: from ``muf.curvature_at_3000_km`` and the distance).

    Raises
    ------
    GridError
        If an end or the middle of the path, or the time, is outside a gridded medium.
    """
    p = default_parameters() if params is None else params
    plane, distance = Plane.towards(medium, (tx_lat_deg, tx_lon_deg), (rx_lat_deg, rx_lon_deg), float(time_s), p)
    middle = geo.destination(plane.lat_deg, plane.lon_deg, plane.azimuth_deg, 0.5 * distance)
    require_known(medium, float(middle[0]), float(middle[1]), plane.time_s, "middle of the path")
    return _secant_law(plane, distance, _curvature_factor(distance, p) if curvature_factor is None else float(curvature_factor))


__all__ = ["Muf", "MufEstimate", "muf", "muf_estimate"]
