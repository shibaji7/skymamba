# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Fans of rays in one great-circle plane, refined where they land near a distance or nearest to the transmitter.

A fan is cut into branches: neighbouring rays that land and turn in the same layer. Along a branch the landing distance is a smooth
function of the elevation. It grows without limit towards the end of a branch where the next ray penetrates. Each round of the search
traces one more fan, with rays

- between two rays of a branch on either side of the distance (a cubic through the neighbours says where),
- around the lowest and highest landing distances of a branch, if they may pass the distance,
- between the last ray of a branch and the next ray, if the distance may lie in between.

**Jumps.** Above a thin layer that is tilted or rippled, some rays come down on it, run along it for a while, and leave it upwards or
downwards. Between two such rays the landing distance jumps by hundreds of kilometres, and every distance in between belongs to rays that
balance on the layer, within an angle that shrinks exponentially with the time they stay. No search ends there. An interval narrower than
``finest_step_deg`` across which the distance still changes faster than ``steepest_km_deg`` is such a jump: it is left, and counted.

One fan of a hundred rays costs hardly more time than one ray, so every round uses many. For the same reason the searches of several
frequencies go on side by side: a search is a generator that asks for elevations and is given the rays (`Asking`), and `side_by_side`
traces what all of them ask for in one call. No search sees another one.

**Several hops** (O and X rays). A `Plane` with ``later`` hops gives the fan of the last landings, and the search is the same. So it also
finds rays whose hops differ: a hop may turn in another layer than the one before, or go up much steeper under a tilted ionosphere.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import partial
from itertools import pairwise
from typing import Any, NamedTuple, TypeAlias, TypeVar
from warnings import warn

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, Mode, RayPath, RayStatus
from ..errors import AccuracyWarning, InputError
from ..parameters import ParameterSet
from ..raytrace.homing import declares_layers
from ..raytrace.magnetoionic import trace_many
from ..raytrace.multihop import multihop_each
from ..raytrace.ray2d import trace_plane
from ..tools import geo
from ._aim import Aim, track_km
from ._common import positive, require_known
from ._layers import Layer, layers_of

_INSIDE = np.arange(1, 17) / 17.0
_MIDDLE = np.array([0.5])
_PER_TURN = 3  # arrays that _near_turns gives for each turn
_CUBIC_ROUNDS = 3  # a smooth branch needs no more; evenly spread rays then close in 17 times faster on a jump
_AROUND = np.array([-0.1, -0.01, -0.001, 0.0, 0.001, 0.01, 0.1])
_NARROWEST_DEG = 1e-9
_SMALLEST_JUMP_KM = 10.0
_LOPSIDED = 20.0
_BEFORE = "hops_before"
_ONCE_ROUND_KM = 2.0 * np.pi * RE_KM
_GAIN = 1e-3  # of tol_km: a turn that is known better is not refined further


@dataclass(frozen=True)
class Search:
    """Settings of the search; ``defaults/sounding.toml`` explains each."""

    min_elevation_deg: float
    elevation_step_deg: float
    gap_parts: float
    finest_step_deg: float
    steepest_km_deg: float
    tol_km: float
    max_rounds: float
    frequencies_at_once: float

    @classmethod
    def read(cls, params: ParameterSet) -> Search:
        """Take the values from the parameters."""
        out = cls(**{f.name: positive(params, f"sounding.{f.name}") for f in fields(cls)})
        if out.min_elevation_deg >= 90.0:  # noqa: PLR2004 - the zenith
            raise InputError(f"sounding.min_elevation_deg must be below 90, got {out.min_elevation_deg}")
        return out


@dataclass(frozen=True)
class Plane:
    """Where the rays start and in which plane they go."""

    medium: Medium
    lat_deg: float
    lon_deg: float
    azimuth_deg: float
    time_s: float
    params: ParameterSet
    farthest_km: float | None = None
    """Rays are not followed farther along the ground than this; None: to the end."""
    mode: Mode = Mode.ISOTROPIC
    """ISOTROPIC rays stay in the plane. O and X rays leave it, and are aimed so that they land on its great circle (`._aim`)."""
    target_km: float | None = None
    """Distance of the receiver; None if there is none, and all rays count alike."""
    later: tuple[Mode, ...] = ()
    """O or X on each hop after the first, whose wave is ``mode``. A ray lands where its last hop does."""
    aimed: bool = True
    """False: O and X rays start in the plane, with the elevations asked for, and land where they do."""
    aim: Aim = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tol, tries, far = (positive(self.params, f"sounding.{n}") for n in ("tol_km", "max_aim_corrections", "far_from_receiver"))
        object.__setattr__(self, "aim", Aim(tol, int(tries) if self.aimed else 0, far, self.target_km))

    @property
    def hops(self) -> int:
        """How often the rays come down."""
        return 1 + len(self.later)

    @classmethod
    def towards(
        cls,
        medium: Medium,
        tx: tuple[float, float],
        rx: tuple[float, float],
        time_s: float,
        params: ParameterSet,
        mode: Mode = Mode.ISOTROPIC,
    ) -> tuple[Plane, float]:
        for lat, lon in (tx, rx):
            checked_place(lat, lon)
        for place, what in ((tx, "transmitter"), (rx, "receiver")):
            require_known(medium, *place, time_s, what)
        distance = float(geo.distance_km(*tx, *rx))
        if distance == 0.0:
            raise InputError("transmitter and receiver are at the same place: use a vertical ionogram")
        farthest = distance + positive(params, "sounding.beyond_km")
        return cls(medium, *tx, float(geo.azimuth_deg(*tx, *rx)), time_s, params, farthest, mode, distance), distance

    def along_km(self, rays: Sequence[RayPath]) -> FloatArray:
        """Distance of the ends of rays along the great circle, negative behind the transmitter.

        After several hops it may be more than half of the way round the Earth: the turn is the one nearest to the sum of the hops.
        """
        along = track_km(rays, self.lat_deg, self.lon_deg, self.azimuth_deg)[0]
        if self.hops > 1:
            ends = np.array([[(h.lat_deg[k], h.lon_deg[k]) for k in (0, -1)] for r in rays for h in hops_of(r)])
            covered = geo.distance_km(*ends[:, 0].T, *ends[:, 1].T).reshape(len(rays), self.hops).sum(axis=1)
            along += _ONCE_ROUND_KM * np.round((covered - along) / _ONCE_ROUND_KM)
        return along

    def beside_km(self, ray: RayPath) -> float:
        """Distance of the end of a ray from the great circle, positive to the right of it."""
        return float(track_km([ray], self.lat_deg, self.lon_deg, self.azimuth_deg)[1][0])

    def _longer_steps(self) -> ParameterSet:
        """Settings of the O and X rays: the steps of the search in `skymamba.raytrace.homing`, where no thin layer can be missed."""
        if not declares_layers(self.medium):
            return self.params
        factor = positive(self.params, "homing.search_step_factor")
        names = ("ray3d.max_step_km", "ray3d.max_height_step_km")
        return self.params.with_overrides({n: factor * self.params.number(n) for n in names})

    def shoot(self, freq_hz: float, elevation_deg: FloatArray) -> Fan:
        """Trace rays of one frequency and say where they land."""
        return self.shoot_all([(freq_hz, elevation_deg)])[0]

    def shoot_all(self, wanted: Sequence[tuple[float, FloatArray]]) -> list[Fan]:
        """Trace the rays of several frequencies together, and sort them into one fan for each."""
        freq = np.repeat([f for f, _ in wanted], [el.size for _, el in wanted])
        elevation = np.concatenate([np.asarray(el, dtype=float) for _, el in wanted])
        place: dict[str, Any] = {"tx_lat_deg": self.lat_deg, "tx_lon_deg": self.lon_deg}
        options: dict[str, Any] = {"time_s": self.time_s, "max_ground_km": self.farthest_km, "params": self.params}
        if self.mode is Mode.ISOTROPIC:
            rays = trace_plane(self.medium, freq, elevation, self.azimuth_deg, **place, **options)
        else:
            options |= {"params": self._longer_steps(), "stop_alt_km": positive(self.params, "sounding_layers.top_km")}
            trace = partial(trace_many, self.medium, mode=self.mode, **place, **options)
            if self.hops > 1:
                trace = partial(self._last_hops, **place, **options)
            rays = self.aim.shoot(trace, freq, elevation, (self.lat_deg, self.lon_deg, self.azimuth_deg))
        warn_of_the_side(rays)
        landed = np.array([r.landed for r in rays], dtype=np.bool_)
        layer, distance = np.full(len(rays), None, dtype=object), np.full(len(rays), np.nan)
        kept = np.empty(len(rays), dtype=object)
        kept[:] = rays
        if landed.any():
            down = [r for r in rays if r.landed]
            distance[landed] = self.along_km(down)
            layer[landed] = self._layers([h for r in down for h in hops_of(r)])
        ends = np.cumsum([0, *(el.size for _, el in wanted)]).tolist()
        return [Fan(elevation[a:b], distance[a:b], layer[a:b], kept[a:b]) for a, b in pairwise(ends)]

    def _last_hops(
        self, freq_hz: FloatArray, elevation_deg: FloatArray, azimuth_deg: FloatArray, **options: Any
    ) -> list[RayPath]:
        """The last hop of each ray, which `hops_of` turns into all of them; one that does not land ends the ray."""
        each, many = (freq_hz.tolist(), elevation_deg.tolist(), azimuth_deg.tolist()), [self.hops] * freq_hz.size
        tracers = [partial(trace_many, mode=wave) for wave in (self.mode, *self.later)]
        rays = multihop_each(tracers, self.medium, *each, max_hops=many, **options)
        return [replace(hops[-1], meta={**hops[-1].meta, _BEFORE: tuple(hops[:-1])}) for hops in rays]

    def _layers(self, hops: Sequence[RayPath]) -> npt.NDArray[np.object_]:
        """Where rays turned, from all their hops one after the other: a `Layer`, or for example ``F+Es`` if the hops of a ray differ."""
        top = [int(np.argmax(h.alt_km)) for h in hops]
        lat, lon = (np.array([getattr(h, n)[i] for h, i in zip(hops, top, strict=True)]) for n in ("lat_deg", "lon_deg"))
        names = layers_of(self.medium, lat, lon, np.array([h.meta["apex_km"] for h in hops]), self.time_s, self.params)
        out = names[:: self.hops].copy()
        for i, own in enumerate(names.reshape(-1, self.hops).tolist()):
            if len(set(own)) > 1:
                out[i] = "+".join(own)
        return out


def hops_of(ray: RayPath) -> list[RayPath]:
    """All hops of a ray of a fan, in order."""
    return [*ray.meta.get(_BEFORE, ()), ray]


def warn_of_the_side(rays: Sequence[RayPath]) -> None:
    """Say that rays ended where a gridded medium ends: nobody knows where they would have landed."""
    gone = sum(r.status is RayStatus.LEFT_GRID for r in rays)
    if gone:
        text = f"{gone} of {len(rays)} rays left the medium through a side before they landed"
        warn(f"{text}: paths there are not known, take a wider grid", AccuracyWarning, stacklevel=3)


def checked_place(lat_deg: float, lon_deg: float) -> None:
    """Refuse a place that is not on Earth."""
    if not (abs(lat_deg) <= 90.0 and np.isfinite(lon_deg)):  # noqa: PLR2004 - a latitude
        raise InputError(f"bad position ({lat_deg}, {lon_deg})")


def checked_frequency(freq_hz: float) -> float:
    """Refuse a frequency that is not positive."""
    if not (np.isfinite(freq_hz) and freq_hz > 0):
        raise InputError(f"freq_hz must be positive, got {freq_hz}")
    return float(freq_hz)


class Fan(NamedTuple):
    """Rays in order of elevation."""

    elevation_deg: FloatArray
    distance_km: FloatArray
    """Landing distance, NaN for a ray that does not land."""
    layer: npt.NDArray[np.object_]
    """`Layer` in which it turned, a text like ``F+Es`` if its hops differ, None for a ray that does not land."""
    ray: npt.NDArray[np.object_]

    def merged(self, other: Fan) -> Fan:
        """Both fans together, each elevation once."""
        elevation, first = np.unique(np.concatenate([self.elevation_deg, other.elevation_deg]), return_index=True)
        distance = np.concatenate([self.distance_km, other.distance_km])[first]
        return Fan(elevation, distance, *(np.concatenate(v)[first] for v in ((self.layer, other.layer), (self.ray, other.ray))))

    def only(self, layer: Layer | None) -> Fan:
        """The fan with the rays of other layers counted as not landed; None keeps all."""
        if layer is None:
            return self
        other = self.layer != layer
        distance, name = np.where(other, np.nan, self.distance_km), self.layer.copy()
        name[other] = None
        return self._replace(distance_km=distance, layer=name)

    def joined(self) -> npt.NDArray[np.bool_]:
        """For each interval between neighbours: both ends belong to one branch."""
        return np.asarray((self.layer[1:] == self.layer[:-1]) & (self.layer[1:] != None))  # noqa: E711 - elementwise


class Found(NamedTuple):
    """A ray that lands at the distance."""

    elevation_deg: float
    slope_km_deg: float
    """Change of the landing distance with the elevation: negative for the low ray, positive for the high ray."""
    miss_km: float
    layer: Layer | str
    ray: RayPath


class Shortest(NamedTuple):
    """The ray that lands nearest to the transmitter."""

    distance_km: float
    elevation_deg: float
    layer: Layer
    ray: RayPath
    at_edge: bool
    """It is the lowest ray of the fan: a lower one would land nearer still."""
    overhead: bool = False
    """The ray straight up lands too. Where it drifts ahead, a ray that starts a little backwards lands at the transmitter."""


_T = TypeVar("_T")
Asking: TypeAlias = Generator[FloatArray, Fan, _T]
"""A search for one frequency: it yields the elevations that it wants, is sent the fan of these rays, and returns its result."""


def side_by_side(plane: Plane, searches: Sequence[tuple[float, Asking[_T]]], at_once: float) -> list[_T]:
    """Run searches, each with its frequency, ``at_once`` of them together, and return their results in order."""
    out: dict[int, _T] = {}
    waiting, size = list(range(len(searches))), max(int(at_once), 1)
    fans: dict[int, Fan | None] = {}
    while fans or waiting:
        while waiting and len(fans) < size:  # one that ends makes room for the next
            fans[waiting.pop(0)] = None
        wanted = {}
        for k, fan in fans.items():
            freq, search = searches[k]
            try:
                wanted[k] = freq, (next(search) if fan is None else search.send(fan))
            except StopIteration as end:
                out[k] = end.value
        fans = dict(zip(wanted, plane.shoot_all(list(wanted.values())), strict=True)) if wanted else {}
    return [out[k] for k in range(len(searches))]


def first_elevations(search: Search) -> FloatArray:
    """Elevations of the first fan, from the lowest to the zenith."""
    n = int(np.ceil((90.0 - search.min_elevation_deg) / search.elevation_step_deg)) + 1
    return np.linspace(search.min_elevation_deg, 90.0, n)


def _refined(fan: Fan, wanted: list[FloatArray]) -> Asking[Fan | None]:
    """Fan with more rays, or None if there is nothing new to trace."""
    more = np.setdiff1d(np.concatenate([np.zeros(0), *wanted]), fan.elevation_deg)
    return fan.merged((yield more)) if more.size else None


def _inner(lo: float, hi: float, parts: FloatArray) -> FloatArray:
    return np.asarray(lo + (hi - lo) * parts)


def _jumps(fan: Fan, miss: FloatArray, search: Search) -> npt.NDArray[np.bool_]:
    """For each interval: it is as narrow as rays are looked for, and the distance changes too fast for a branch.

    Rounding errors change the distance as fast next to penetration, but only by a few km (3 km for a high ray at 0.95 of the MUF).
    """
    width, change = np.diff(fan.elevation_deg), np.abs(np.diff(miss))
    return np.asarray(
        (width <= search.finest_step_deg) & (change > np.maximum(search.steepest_km_deg * width, _SMALLEST_JUMP_KM))
    )


def _near_crossings(fan: Fan, miss: FloatArray, search: Search, late: bool) -> list[FloatArray]:
    """Elevations between neighbours of a branch that land on either side of the distance.

    ``late``: a smooth branch would be done, so rays are spread evenly where the distance changes much, as they close in faster on a jump.
    Where it changes little the reason is rounding, and more rays would only find more crossings of the noise.
    """
    el, joined, out = fan.elevation_deg, fan.joined(), []
    jump = _jumps(fan, miss, search)
    todo = []
    for cross in _groups(fan, miss, search):
        best = [_nearer(i, miss) for i in cross.tolist()]
        ends = {best[0], best[-1]} if cross.size % 2 == 0 else {min(best, key=lambda k: abs(miss[k]))}
        # next to the skip distance one ray may be the best for two crossings
        if len(ends) < 2 - cross.size % 2 or any(abs(miss[k]) > search.tol_km for k in ends):
            todo += [i for i in {int(cross[0]), int(cross[-1])} if el[i + 1] - el[i] > _NARROWEST_DEG and not jump[i]]
    for i in todo:
        width = el[i + 1] - el[i]
        lo = i - 1 if i > 0 and joined[i - 1] else i
        hi = i + 2 if i + 1 < joined.size and joined[i + 1] else i + 1
        guess = root(el[lo : hi + 1], miss[lo : hi + 1], i - lo)
        out.append(np.clip(guess + width * _AROUND, el[i] + 1e-3 * width, el[i + 1] - 1e-3 * width))
        out.append(el[i] + width * (_INSIDE if late and abs(miss[i + 1] - miss[i]) > _SMALLEST_JUMP_KM else _MIDDLE))
    return out


def root(x: FloatArray, y: FloatArray, i: int) -> float:
    """Zero between ``x[i]`` and ``x[i + 1]`` of the polynomial through all points, by bisection."""
    lo, hi, low_side = x[i], x[i + 1], y[i] > 0
    scale = np.polyfit((x - x[i]) / (x[i + 1] - x[i]), y, x.size - 1)
    a, b = 0.0, 1.0
    for _ in range(50):
        middle = 0.5 * (a + b)
        a, b = (middle, b) if (np.polyval(scale, middle) > 0) == low_side else (a, middle)
    return float(lo + (hi - lo) * a)


def _crossings(fan: Fan, miss: FloatArray) -> npt.NDArray[np.int64]:
    """Index of the lower ray of each pair of neighbours in a branch that land on either side of the distance."""
    return np.flatnonzero(fan.joined() & ((miss[:-1] > 0) != (miss[1:] > 0)))


def _nearer(i: int, miss: FloatArray) -> int:
    """Of the two rays of a crossing, the one with the smaller miss."""
    return i if abs(miss[i]) <= abs(miss[i + 1]) else i + 1


def _groups(fan: Fan, miss: FloatArray, search: Search) -> list[npt.NDArray[np.int64]]:
    """Crossings, those together that the search cannot tell apart.

    Next to penetration, or where low and high ray merge, the misses of neighbouring rays differ by less than their rounding errors, and
    change sign many times where one ray lands. Crossings belong together if they are less than ``finest_step_deg`` apart, or if every ray
    between them lands within ``tol_km``. An odd number of them is one ray, an even number is a low and a high ray about to merge.
    """
    crossings = _crossings(fan, miss)
    apart = [
        j
        for j, (a, b) in enumerate(pairwise(crossings.tolist()), start=1)
        if fan.elevation_deg[b] - fan.elevation_deg[a + 1] > search.finest_step_deg
        and not np.all(np.abs(miss[a + 1 : b + 1]) <= search.tol_km)
    ]
    return [g for g in np.split(crossings, apart) if g.size]


def _turns(fan: Fan, value: FloatArray) -> list[tuple[int, float, float]]:
    """Lowest values inside branches: index, value at the lowest point of a parabola through it and its neighbours, and its place."""
    joined, el, out = fan.joined(), fan.elevation_deg, []
    for i in np.flatnonzero(joined[:-1] & joined[1:]) + 1:
        a, b, c = value[i - 1 : i + 2]
        if a >= b < c:
            x = el[i - 1 : i + 2] - el[i]
            bend, slope, _ = np.polyfit(x, [a - b, 0.0, c - b], 2)
            at = -0.5 * slope / bend if bend > 0 else 0.0
            out.append((int(i), float(b + (bend * at + slope) * at if bend > 0 else b), float(el[i] + at)))
    return out


def _hidden_turns(fan: Fan, value: FloatArray, tol_km: float) -> list[tuple[int, float]]:
    """Intervals of a branch in which a lower value may hide, each with the lowest that is likely.

    They are beside the lowest ray of a branch, if another ray or the end of the branch is very close on its other side: a parabola through
    the three says little then, and at an end there is none.
    """
    joined, width, out = fan.joined(), np.diff(fan.elevation_deg), []
    below, above = slice(None, -1), slice(1, None)
    for step, wide, near in ((0, below, above), (1, above, below)):  # the wide interval is below the ray, or above it
        far, other = (value[:-2], value[2:]) if step == 0 else (value[2:], value[:-2])
        with np.errstate(invalid="ignore"):
            drop = far - value[1:-1]
            lowest = ~joined[near] | (other >= value[1:-1])
            hides = joined[wide] & lowest & (width[wide] > _LOPSIDED * width[near]) & (drop > tol_km)
        out += [(int(i) + step, float(value[i + 1] - drop[i])) for i in np.flatnonzero(hides).tolist()]
    return out


def _near_turns(fan: Fan, miss: FloatArray, search: Search) -> list[FloatArray]:
    """Elevations around the shortest and the longest distances of a branch that may still pass the distance asked for."""
    el, out = fan.elevation_deg, []
    for sign in (1.0, -1.0):
        size = sign * miss
        done: list[float] = []  # rounding makes many turns out of one: the best of those too close to tell apart is enough
        for i, lowest, at in sorted(_turns(fan, size), key=lambda turn: float(size[turn[0]])):
            value, width = size[i], el[i + 1] - el[i - 1]
            worth = width > search.finest_step_deg or (value - lowest > _GAIN * search.tol_km and width > _NARROWEST_DEG)
            known = any(abs(el[i] - other) <= search.finest_step_deg for other in done)
            if value > 0 and lowest <= value - lowest + search.tol_km and worth and not known:
                done.append(float(el[i]))
                out += [_inner(el[i - 1], el[i], _INSIDE), _inner(el[i], el[i + 1], _INSIDE), np.array([at])]
        for k, likely in _hidden_turns(fan, size, search.tol_km):
            if min(size[k], size[k + 1]) > 0 >= likely:
                out.append(_inner(el[k], el[k + 1], _INSIDE))
    return out


def _near_ends(fan: Fan, miss: FloatArray, search: Search) -> list[FloatArray]:
    """Elevations between the end of a branch and the next ray, where the distance is not yet between two rays of the branch."""
    el, joined, out = fan.elevation_deg, fan.joined(), []
    parts = np.arange(1, int(search.gap_parts)) / int(search.gap_parts)
    for i in np.flatnonzero(~joined).tolist():
        if el[i + 1] - el[i] <= search.finest_step_deg:
            continue
        for end, inward in ((i, i - 1), (i + 1, i + 2)):
            if fan.layer[end] is None:
                continue
            inside = 0 <= inward < el.size and fan.layer[inward] == fan.layer[end]
            rising = inside and miss[end] > miss[inward]
            if not (rising and miss[end] > 0):
                out.append(_inner(el[i], el[i + 1], parts))
                break
    return out


def at_the_end(fan: Fan, elevation_deg: float, search: Search) -> bool:
    """Whether a branch ends within ``finest_step_deg`` of a ray: it needs a finer launch angle than is looked for."""
    el, ends = fan.elevation_deg, np.flatnonzero(~fan.joined())
    above, below = el[ends + 1] - elevation_deg, elevation_deg - el[ends]
    close = search.finest_step_deg
    return bool((((above > 0) & (above <= close)) | ((below > 0) & (below <= close))).any())


class Landing(NamedTuple):
    """Rays that land at a distance."""

    found: list[Found]
    """In order of elevation."""
    fan: Fan
    """All rays traced."""
    left: int
    """Places of the fan where rays may land at the distance that were not found: jumps, and what ``max_rounds`` did not finish."""


def land_at(fan: Fan, distance_km: float, search: Search) -> Asking[Landing]:
    """All rays that land at a distance."""
    left, unfinished = 0, np.zeros(0)
    for done in range(int(search.max_rounds) + 1):
        miss = fan.distance_km - distance_km
        beside = [_near_turns(fan, miss, search), _near_ends(fan, miss, search)]
        if done == int(search.max_rounds):
            unfinished = np.array([float(np.median(el)) for el in [*beside[0][::_PER_TURN], *beside[1]]])
            break
        near = _near_crossings(fan, miss, search, late=done >= _CUBIC_ROUNDS)
        more = yield from _refined(fan, [*near, *beside[0], *beside[1]])
        if more is None:
            break
        fan = more
    miss = fan.distance_km - distance_km
    found: list[Found] = []
    for cross in _groups(fan, miss, search):
        lower, upper = int(cross[0]), int(cross[-1]) + 1
        if cross.size % 2:
            k = min((_nearer(i, miss) for i in cross.tolist()), key=lambda k: abs(miss[k]))
            rays = [(k, lower, upper)]
        else:
            rays = [(_nearer(i, miss), i, i + 1) for i in (lower, upper - 1)]
            rays = rays if rays[0][0] != rays[1][0] else rays[:1]
        before = len(found)
        for k, a, b in rays:
            if abs(miss[k]) <= search.tol_km:
                slope = float((miss[b] - miss[a]) / (fan.elevation_deg[b] - fan.elevation_deg[a]))
                found.append(Found(float(fan.elevation_deg[k]), slope, float(miss[k]), fan.layer[k], fan.ray[k]))
        left += len(found) == before  # the distance jumps past the receiver
    for el in unfinished.tolist():  # next to a ray that was found it is rounding noise
        left += all(abs(el - f.elevation_deg) > search.finest_step_deg for f in found)
    return Landing(found, fan, left)


def shortest_landing(
    search: Search, layer: Layer | None = None, first: Fan | FloatArray | None = None
) -> Asking[Shortest | None]:
    """The ray that lands nearest to the transmitter, ahead of it; None if no ray lands.

    ``first`` is the first fan if it is traced already, or its elevations (None: `first_elevations`).
    """
    fan = first if isinstance(first, Fan) else (yield first_elevations(search) if first is None else first)
    fan = fan.only(layer)
    best: Shortest | None = None
    for _ in range(int(search.max_rounds)):
        landed = np.flatnonzero(np.isfinite(fan.distance_km))
        size = np.abs(fan.distance_km)
        if not landed.size:
            return None
        k = int(landed[np.argmin(size[landed])])
        best = Shortest(
            float(size[k]), float(fan.elevation_deg[k]), fan.layer[k], fan.ray[k], k == 0, bool(landed[-1] == size.size - 1)
        )
        if _crossings(fan, fan.distance_km).size or size[k] <= search.tol_km:
            return best._replace(distance_km=0.0)
        wanted, lowest = _around_shortest(fan, size, search)
        if lowest is not None and lowest.distance_km < best.distance_km:
            best = best._replace(distance_km=lowest.distance_km, elevation_deg=lowest.elevation_deg)
        more = yield from _refined(fan, wanted)
        if more is None:
            break
        fan = more.only(layer)
    return best


class _Lowest(NamedTuple):
    distance_km: float
    elevation_deg: float


def _around_shortest(fan: Fan, size: FloatArray, search: Search) -> tuple[list[FloatArray], _Lowest | None]:
    """Elevations around every distance that may turn out to be the shortest, and the shortest by a parabola."""
    el, wanted, lowest = fan.elevation_deg, [], None
    least = float(np.nanmin(size))
    for i, value, at in _turns(fan, size):
        if value > least + search.tol_km:
            continue
        if size[i] - value > search.tol_km:
            wanted += [_inner(el[i - 1], el[i], _INSIDE), _inner(el[i], el[i + 1], _INSIDE), np.array([at])]
        elif lowest is None or value < lowest.distance_km:
            lowest = _Lowest(value, at)
    hidden = [_inner(el[i], el[i + 1], _INSIDE) for i, value in _hidden_turns(fan, size, search.tol_km) if value < least]
    wanted += hidden
    for i in np.flatnonzero(~fan.joined()).tolist():  # the distance may fall towards the end of a branch
        for end, inward in ((i, i - 1), (i + 1, i + 2)):
            inside = 0 <= inward < el.size and fan.layer[inward] == fan.layer[end]
            falling = fan.layer[end] is not None and not (inside and size[end] > size[inward])
            room = size[end] - (size[inward] - size[end] if inside else np.inf)
            if falling and room < least and el[i + 1] - el[i] > search.finest_step_deg:
                wanted.append(_inner(el[i], el[i + 1], _INSIDE))
                break
    return wanted, lowest


__all__ = [
    "Asking",
    "Fan",
    "Found",
    "Landing",
    "Plane",
    "Search",
    "Shortest",
    "at_the_end",
    "checked_frequency",
    "checked_place",
    "first_elevations",
    "hops_of",
    "land_at",
    "root",
    "shortest_landing",
    "side_by_side",
    "warn_of_the_side",
]
