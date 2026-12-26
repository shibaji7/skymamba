# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Oblique ionogram: the group path of every ray between two places, against frequency.

**In a plane** (``tracer="plane"``) the rays are those of `skymamba.raytrace.ray2d` on the great circle. A fan is refined until every ray
that lands at the receiver is known to ``sounding.tol_km`` (`skymamba.sounding._fan`).

**Several hops.** The first hop is looked for at the distance divided by the number of hops. In a medium whose density depends on height
only, the other hops are copies of it. In any other medium every hop is traced from the place where the ray landed, and the elevation is
corrected until the last hop lands at the receiver (within ``sounding.hop_tol_km``). A ray is left out with an `AccuracyWarning` if this
search does not end, or if the first elevation tried does not come back from every hop. Rays whose hops turn in different layers are found
only if a ray of the first hop at that fraction of the distance leads to them. O and X rays are looked for by where their last hop lands,
from all elevations, so none of this holds for them.

**In three dimensions** (``tracer="3d"``) `skymamba.raytrace.homing.home` finds the rays of one hop, also off the great circle. It takes
many times longer.

**O and X** (``mode="O"`` or ``"X"``). The rays are those of that wave in three dimensions (`skymamba.raytrace.magnetoionic`), and of the
same wave on every hop. The ground turns a part of the power of each wave into the other one: nearly all of it for low rays along the
magnetic meridian. ``mode="both"`` gives the paths that change from O to X or back at the ground as well, and ``ground_loss_db`` tells which
of them carry the power. With ``tracer="plane"`` the fan is the same as without the
field, and every ray is aimed so that it lands on the great circle: rays that would have to start far to the side of it are not looked for.
``tracer="3d"`` looks for those too. Experimental.

**Low and high.** A ray is ``low`` if a slightly higher elevation lands nearer to the transmitter, and ``high`` if it lands farther away.
In a smooth layer these are the two rays that merge at the maximum usable frequency. High rays closer to penetration than
``sounding.finest_step_deg`` are not found: that is most of those far below the maximum usable frequency, and nearly all of a thin
sporadic-E layer. They carry almost no power.

**Left out:** the magnetic field, unless a ``mode`` is asked for; partial reflection from thin layers (a ray turns or goes through), the
focusing of rays, antennas, and without a ``mode`` the losses at the ground between hops. ``free_space_loss_db`` is the loss of a wave in
free space after the same group path, ``20 log10(4 pi f P' / c)``.
"""

from __future__ import annotations

import copy
import itertools
import warnings
from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from functools import partial
from typing import Literal, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt

from ..absorption import absorption_along_ray
from ..constants import C_KM_S
from ..contracts import Medium, Mode, RayPath
from ..errors import AccuracyWarning, InputError
from ..ionosphere.analytic import LayeredMedium
from ..parameters import ParameterSet, default_parameters
from ..physics.ground import Ground
from ..raytrace import magnetoionic
from ..raytrace.homing import home
from ..raytrace.multihop import ground_loss_db, multihop_each
from ..raytrace.ray2d import trace_each
from ..raytrace.ray3d import trace
from ..tools import geo
from ._common import positive, warn_once
from ._fan import (
    Asking,
    Found,
    Landing,
    Plane,
    Search,
    checked_frequency,
    first_elevations,
    hops_of,
    land_at,
    side_by_side,
    warn_of_the_side,
)
from ._layers import layers_of
from .table import Table, make_table

Tracer = Literal["plane", "3d"]
_UNITS = {
    "freq_hz": "Hz",
    "hops": "1",
    "layer": "",
    "branch": "",
    "elevation_deg": "deg",
    "azimuth_deg": "deg",
    "group_path_km": "km",
    "delay_ms": "ms",
    "apex_km": "km",
    "miss_km": "km",
    "free_space_loss_db": "dB",
    "absorption_db": "dB",
}
_OWN_UNITS = {"waves": "", "ground_loss_db": "dB"}
_BOTH = "both"
_SLOPE_STEP_DEG = 0.01
_AHEAD = 5
_GAIN = 0.9


class _Echo(NamedTuple):
    """One ray from transmitter to receiver, as its hops."""

    hops: Sequence[RayPath]
    copies: int
    """How often the hops are repeated: more than 1 only if one hop stands for all."""
    layer: str
    slope_km_deg: float
    miss_km: float


_Row: TypeAlias = tuple[float, int, _Echo]
"""Frequency, number of hops and ray."""


class _Corrections:
    """Elevations to try, from the misses so far: secant steps, or the middle between a ray that lands and one that does not."""

    def __init__(self, elevation_deg: float, slope_km_deg: float, finest_deg: float) -> None:
        self.elevation_deg, self.slope_km_deg, self.finest_deg = elevation_deg, slope_km_deg, finest_deg
        self.last: tuple[float, float] | None = None
        self.failed_deg = [0.0, 90.0 + 1e-9]
        """The nearest elevations below and above the last good one that do not work."""

    def landed(self, miss_km: float) -> None:
        """Take the miss of the elevation just tried, and set the next one."""
        el = self.elevation_deg
        if self.last is not None:
            self.slope_km_deg = (miss_km - self.last[1]) / (el - self.last[0])
        self.last = el, miss_km
        self.elevation_deg = self._inside(el - miss_km / self.slope_km_deg if self.slope_km_deg != 0 else el)

    def lost(self) -> bool:
        """Note that the elevation just tried does not land; False if there is nothing between it and the last good one."""
        if self.last is None or abs(self.elevation_deg - self.last[0]) < self.finest_deg:
            return False
        self.failed_deg[int(self.elevation_deg > self.last[0])] = self.elevation_deg
        self.elevation_deg = self._inside(self.elevation_deg)
        return True

    def if_lost(self, count: int) -> list[float]:
        """The elevation to try, and up to ``count`` more that `lost` gives one after the other if none of them lands."""
        ahead = copy.copy(self)
        ahead.failed_deg = list(self.failed_deg)
        out = [ahead.elevation_deg]
        while len(out) <= count and ahead.lost():
            out.append(ahead.elevation_deg)
        return out

    def _inside(self, elevation_deg: float) -> float:
        assert self.last is not None
        low, high = self.failed_deg
        return elevation_deg if low < elevation_deg < high else 0.5 * (self.last[0] + (low if elevation_deg <= low else high))


def _several_hops(
    plane: Plane, first: Found, distance_km: float, hops: int
) -> Generator[list[float], list[list[RayPath]], _Echo | None]:
    """Correct the elevation until the last of several hops lands at the receiver; None if that does not work.

    It yields elevations and is sent the hops of the rays that start there. With the next elevation it asks for those that follow if that
    ray and the next ones are lost: they are known beforehand, and take no more time in the same call.
    """
    p = plane.params
    tol, finest = (positive(p, f"sounding.{n}") for n in ("hop_tol_km", "finest_step_deg"))
    search = _Corrections(first.elevation_deg, hops * first.slope_km_deg, finest)
    patience = int(positive(p, "sounding.hop_tries_without_gain"))
    best, worse = np.inf, 0
    known: dict[float, list[RayPath]] = {}
    for _ in range(int(positive(p, "sounding.max_hop_corrections"))):
        el, before = search.elevation_deg, search.last
        if el not in known:
            asked = search.if_lost(_AHEAD)
            known = dict(zip(asked, (yield asked), strict=True))
        rays = known[el]
        if len(rays) < hops or not rays[-1].landed:
            warn_of_the_side(rays[-1:])
            if not search.lost():
                return None
            continue
        miss = _along_km(plane, rays) - distance_km
        if before is None or before[0] != el:
            search.landed(miss)
        if abs(miss) <= tol:
            names = [_layer(plane, r) for r in rays]
            return _Echo(rays, 1, "+".join(names) if len(set(names)) > 1 else names[0], search.slope_km_deg, miss)
        best, worse = (abs(miss), 0) if abs(miss) < _GAIN * best else (best, worse + 1)
        if search.elevation_deg == el or worse >= patience:
            return None
    return None


class _Candidate(NamedTuple):
    """A ray whose first hop lands where it should; the others are still to be traced."""

    freq_hz: float
    hops: int
    first: Found


def _all_hops(plane: Plane, candidates: Sequence[_Candidate], distance_km: float) -> list[_Echo | None]:
    """Correct all candidates side by side: in each round one call of the tracer for every hop."""
    out: list[_Echo | None] = [None] * len(candidates)
    searches = [_several_hops(plane, c.first, distance_km, c.hops) for c in candidates]
    asked = {i: next(s) for i, s in enumerate(searches)}
    place = {"tx_lat_deg": plane.lat_deg, "tx_lon_deg": plane.lon_deg}
    while asked:
        wanted = [(candidates[i], el) for i, elevations in asked.items() for el in elevations]
        rays = iter(
            multihop_each(
                trace_each,
                plane.medium,
                [c.freq_hz for c, _ in wanted],
                [el for _, el in wanted],
                plane.azimuth_deg,
                **place,
                max_hops=[c.hops for c, _ in wanted],
                time_s=plane.time_s,
                params=plane.params,
            )
        )
        again = {}
        for i, elevations in asked.items():
            try:
                again[i] = searches[i].send([next(rays) for _ in elevations])
            except StopIteration as end:
                out[i] = end.value
        asked = again
    return out


def _along_km(plane: Plane, rays: Sequence[RayPath]) -> float:
    """Distance covered by all hops; each is measured on its own, so the sum may pass half of the way round the Earth."""
    ends = [(plane.lat_deg, plane.lon_deg), *((float(r.lat_deg[-1]), float(r.lon_deg[-1])) for r in rays)]
    return float(sum(geo.distance_km(*a, *b) for a, b in itertools.pairwise(ends)))


def _layer(plane: Plane, ray: RayPath) -> str:
    top = int(np.argmax(ray.alt_km))
    at = ray.lat_deg[top : top + 1], ray.lon_deg[top : top + 1]
    return str(layers_of(plane.medium, *at, np.array([ray.meta["apex_km"]]), plane.time_s, plane.params)[0])


def _first_hops(freq_hz: float, distance_km: float, hops: Sequence[int], search: Search) -> Asking[tuple[list[_Candidate], int]]:
    """Every ray of one frequency whose first hop lands where it should, and the number of places where more may be."""
    fan, out, left = (yield first_elevations(search)), [], 0
    for n in hops:
        landing = yield from land_at(fan, distance_km / n, search)
        fan, left = landing.fan, left + landing.left
        out += [_Candidate(freq_hz, n, f) for f in landing.found]
    return out, left


def _in_plane(plane: Plane, freqs_hz: Sequence[float], distance_km: float, hops: Sequence[int]) -> tuple[list[_Row], list[str]]:
    """Every isotropic ray in the plane, in order of frequency, hops and elevation, and what to warn of: the rays left out."""
    search = Search.read(plane.params)
    searches = [(f, _first_hops(f, distance_km, hops, search)) for f in freqs_hz]
    each = side_by_side(plane, searches, search.frequencies_at_once)
    candidates = [c for found, _ in each for c in found]
    alike = isinstance(plane.medium, LayeredMedium)
    traced = iter(_all_hops(plane, [c for c in candidates if c.hops > 1 and not alike], distance_km))
    out, lost = [], 0
    for c in candidates:
        n, f = c.hops, c.first
        one = n == 1 or alike
        echo = _Echo([f.ray], n, str(f.layer), n * f.slope_km_deg, n * f.miss_km) if one else next(traced)
        if echo is None:
            lost += 1
        else:
            out.append((c.freq_hz, n, echo))
    notes = _left_out(sum(places for _, places in each), search)
    if lost:
        notes.append(f"{lost} candidates of several hops did not lead to the receiver and are left out")
    return out, notes


def _own_waves(
    plane: Plane, freqs_hz: Sequence[float], distance_km: float, chains_of: Sequence[tuple[Mode, ...]]
) -> tuple[list[_Row], list[str]]:
    """O and X rays aimed along the great circle, in order of frequency, hops, waves and elevation, and what to warn of.

    ``chains_of`` has the wave of each hop.
    """
    search = Search.read(plane.params)
    rows, aside, left = [], 0, 0
    for waves in chains_of:
        n, chains = len(waves), replace(plane, mode=waves[0], later=waves[1:])
        each = side_by_side(chains, [(f, _landing(distance_km, search)) for f in freqs_hz], search.frequencies_at_once)
        left += sum(landing.left for landing in each)
        for k, landing in enumerate(each):
            aimed = [f for f in landing.found if abs(chains.beside_km(f.ray)) <= search.tol_km]
            aside += len(landing.found) - len(aimed)
            rows += [(k, n, _Echo(hops_of(f.ray), 1, str(f.layer), f.slope_km_deg, f.miss_km)) for f in aimed]
    rows.sort(key=lambda row: row[:2])  # the elevations stay in order
    return [(freqs_hz[k], n, echo) for k, n, echo in rows], [*_left_out(left, search), *_beside(aside)]


def _landing(distance_km: float, search: Search) -> Asking[Landing]:
    return (yield from land_at((yield first_elevations(search)), distance_km, search))


def _left_out(places: int, search: Search) -> list[str]:
    text = f"{places} branches of rays are left out: there the landing distance jumps past the receiver between launch angles"
    why = f"{search.finest_step_deg:g} deg apart (sounding.finest_step_deg), or sounding.max_rounds was not enough"
    return [f"{text} {why}"] if places else []


def _beside(rays: int) -> list[str]:
    text = "rays could not be aimed at the receiver and are left out: they land beside the great circle"
    return [f"{rays} {text}"] if rays else []


def _chains(modes: Sequence[Mode], many: Sequence[int]) -> list[tuple[Mode, ...]]:
    """The wave on each hop: the same on all for one mode, and for two every way to choose one of them on each hop."""
    return [waves for n in many for waves in itertools.product(modes, repeat=n)]


def _in_space(plane: Plane, freq_hz: float, rx: tuple[float, float]) -> list[_Echo]:
    """Rays of one hop in three dimensions."""
    ends = {"tx_lat_deg": plane.lat_deg, "tx_lon_deg": plane.lon_deg, "time_s": plane.time_s, "params": plane.params}
    homed = home(plane.medium, freq_hz, rx_lat_deg=rx[0], rx_lon_deg=rx[1], mode=plane.mode, **ends)  # type: ignore[arg-type]
    shoot = trace if plane.mode is Mode.ISOTROPIC else partial(magnetoionic.trace, mode=plane.mode)
    out = []
    for h in homed:
        # the change of the landing distance, from two more rays; at the zenith from one side
        el = np.minimum([h.elevation_deg - _SLOPE_STEP_DEG, h.elevation_deg + _SLOPE_STEP_DEG], 90.0)
        beside = shoot(plane.medium, freq_hz, el, np.full(2, h.azimuth_deg), **ends)  # type: ignore[arg-type]
        near, far = (_along_km(plane, [r]) if r.landed else np.inf for r in beside)
        out.append(_Echo([h.ray], 1, _layer(plane, h.ray), float((far - near) / (el[1] - el[0])), h.miss_km))
    return out


def _row(freq_hz: float, hops: int, echo: _Echo, loss_db: Callable[[RayPath], float]) -> tuple[float | int | str, ...]:
    first = echo.hops[0]
    group = echo.copies * float(echo.hops[-1].group_path_km[-1])  # multihop counts from the first transmitter
    return (
        freq_hz,
        hops,
        echo.layer,
        "low" if echo.slope_km_deg < 0 else "high",
        first.meta["elevation_deg"],
        first.meta["azimuth_deg"],
        group,
        group / C_KM_S * 1e3,
        max(r.meta["apex_km"] for r in echo.hops),
        echo.miss_km,
        20.0 * np.log10(4.0 * np.pi * freq_hz * group / C_KM_S),
        echo.copies * sum(loss_db(r) for r in echo.hops),
    )


def _checked_hops(hops: Sequence[int] | int, tracer: str) -> list[int]:
    many = sorted({hops} if isinstance(hops, int) else set(hops))
    if not many or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in many):
        raise InputError(f"hops must be whole numbers of at least 1, got {hops!r}")
    if tracer not in {"plane", "3d"}:
        raise InputError(f"tracer must be 'plane' or '3d', got {tracer!r}")
    if tracer == "3d" and many != [1]:
        raise InputError("tracer='3d' finds rays of one hop only")
    return many


def oblique_ionogram(  # noqa: PLR0913 - every argument after the frequencies is a keyword
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    rx_lat_deg: float,
    rx_lon_deg: float,
    hops: Sequence[int] | int = 1,
    absorption: Mode | str | None = None,
    tracer: Tracer = "plane",
    mode: Mode | str = Mode.ISOTROPIC,
    ground: Ground | str = "wet",
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> Table:
    """Find the rays between two places on the ground for each frequency, with their group paths.

    Parameters
    ----------
    medium
        The ionosphere.
    freqs_hz
        Wave frequencies.
    tx_lat_deg, tx_lon_deg, rx_lat_deg, rx_lon_deg
        Transmitter and receiver.
    hops
        Number of hops, or several numbers: ``(1, 2)`` gives the rays of one and of two hops.
    absorption
        Mode whose absorption is added (`skymamba.absorption.absorption_along_ray`): ``"isotropic"``, ``"O"`` or ``"X"``. The medium then
        needs collision rates. With a ``mode`` it must be the same (``"both"`` too), and each ray has the loss of its own wave. None: the
        column is NaN.
    tracer
        ``"plane"`` or ``"3d"``.
    mode
        ``"isotropic"`` ignores the magnetic field. ``"O"`` or ``"X"`` gives the rays that are this wave on every hop, and ``"both"``
        every way to be O on some hops and X on the others: four for two hops, eight for three. They need a medium
        with ``b_t``, and for X frequencies above the gyrofrequency. Experimental.
    ground
        What reflects the O and X waves between hops: ``"sea"``, ``"wet"``, ``"medium_dry"``, ``"very_dry"`` or a
        `skymamba.physics.ground.Ground`. For ``ground_loss_db`` only.
    time_s
        Time given to the medium.
    params
        Settings ``sounding.*`` and ``sounding_layers.*``, and those of the tracers (None: the shipped ones).

    Returns
    -------
    Table
        One row for each ray, in the order of the frequencies, the hops and the elevations. No row for a frequency without a ray: that is a
        result, not an error. ``layer`` is ``E``, ``Es`` or ``F``, or for example ``F+Es`` if the hops differ, and ``apex_km`` the greatest
        height of all hops. ``miss_km`` is the distance between the landing point and the receiver.

        With ``mode`` O, X or both there are two more columns. ``waves`` is the wave on each hop, for example ``O+X``. ``ground_loss_db``
        is what the reflections at the ground cost (`skymamba.raytrace.multihop.ground_loss_db`): what the ground takes, and what goes up
        as the other wave.

    Raises
    ------
    GridError
        If the transmitter, the receiver or the time is outside a gridded medium.
    InputError
        For a bad argument, and if a mode is asked for that the medium or a frequency does not allow.

    Warns
    -----
    AccuracyWarning
        If rays leave a gridded medium through a side (tracer ``"plane"``), or rays are given up: of several hops, or O and X rays that
        cannot be aimed at the receiver.
    """
    p = default_parameters() if params is None else params
    freqs = [checked_frequency(f) for f in np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel().tolist()]
    modes = (Mode.O, Mode.X) if mode == _BOTH else (Mode(mode),)
    own = modes != (Mode.ISOTROPIC,)
    many = _checked_hops(hops, tracer)
    if own and absorption not in (None, mode):
        raise InputError(f"rays of the {mode} wave have the absorption of that wave only: use absorption={str(mode)!r}")
    loss_mode = None if absorption is None or own else Mode(absorption)
    what = Ground.of(ground, p)
    rx = float(rx_lat_deg), float(rx_lon_deg)
    plane, distance = Plane.towards(medium, (float(tx_lat_deg), float(tx_lon_deg)), rx, float(time_s), p, modes[0])

    def loss_db(ray: RayPath) -> float:
        return (
            np.nan
            if absorption is None
            else absorption_along_ray(medium, ray, mode=ray.mode if own else loss_mode, time_s=plane.time_s, params=p).total_db
        )

    def at_the_ground(echo: _Echo) -> tuple[str, float]:
        return "+".join(h.mode for h in echo.hops), ground_loss_db(medium, echo.hops, what, time_s=plane.time_s, params=p)

    notes: list[str] = []
    with warn_once():
        if tracer == "3d":
            found = [(f, 1, echo) for f in freqs for wave in modes for echo in _in_space(replace(plane, mode=wave), f, rx)]
        elif own:
            found, notes = _own_waves(plane, freqs, distance, _chains(modes, many))
        else:
            found, notes = _in_plane(plane, freqs, distance, many)
        rows = [(*_row(f, n, echo, loss_db), *(at_the_ground(echo) if own else ())) for f, n, echo in found]
    for note in notes:
        warnings.warn(note, AccuracyWarning, stacklevel=2)
    meta = {
        "tx_lat_deg": plane.lat_deg,
        "tx_lon_deg": plane.lon_deg,
        "rx_lat_deg": rx[0],
        "rx_lon_deg": rx[1],
        "distance_km": distance,
        "freqs_hz": freqs,
        "hops": many,
        "tracer": tracer,
        "mode": str(mode),
        "absorption": None if absorption is None else str(absorption),
        "time_s": plane.time_s,
        "parameters": p.fingerprint(),
    }
    if own:
        meta["ground"] = [what.eps_r, what.sigma_s_m]
    return make_table("oblique ionogram", _UNITS | _OWN_UNITS if own else _UNITS, rows, meta)


__all__ = ["Tracer", "oblique_ionogram"]
