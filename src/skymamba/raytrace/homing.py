# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Find the rays that join a transmitter and a receiver on the ground.

1. A fan of rays cuts elevation and azimuth into cells. The landing points of the corners of a cell show whether it may hold the receiver:
   when it lies among them, or no further away than the size of the cell.
2. Only such cells are cut again, in the angles in which the landing points are not on a line, until linear interpolation between the
   corners predicts the landing points inside. This resolves the skip distance as well as rays that a wave in the ionosphere focuses
   sideways. Where the landing distance jumps past the receiver, or ends because the next ray penetrates, the elevation is cut more finely.
   A narrow strip on the great circle is always searched to the finest elevation step, because all rays are in it when the ionosphere
   has no gradient across the path.
3. Low rays, high rays and rays by different layers each leave their own cells, and each of these gives a candidate.
4. Elevation and azimuth of all candidates are corrected together by Newton's method on the two components of the miss, with
   derivatives from two extra rays per candidate, and the step is cut when a correction does not help.
5. All this uses longer steps than `skymamba.raytrace.ray3d` where the whole medium declares its thin layers (``homing.search_step_factor``;
   it changes landing points by less than 1 m). Each ray found is then traced with the settings of ``[ray3d]``, and corrected with them
   if it misses.

`follow` finds the same rays again at later times, without the search.

**Limits.** These rays are not looked for, and nothing tells that they are missing:

- rays outside the fan: beyond 1150 km it is 5 degrees wide on each side (``azimuth_half_width_deg``). A 30 percent wave of 60 km turned
  rays by up to 8 degrees;
- rays in a cell whose corners all land far from the receiver, when the landing points swing back and forth within one step of the first
  fan (1 degree in elevation, 1.7 degrees in azimuth). Take a finer fan for such structures (``elevation_step_deg``,
  ``homing.min_azimuths``);
- high rays so close to penetration that their range changes by more than 50 km within 2.5e-4 degrees of elevation, or within 0.016 degrees
  if they leave the great circle (``homing.finest_step_deg``, ``homing.finest_tilted_step_deg``). They are
  spread widely and weak. Set the second to 1e-3 to find more of them; a search can then take minutes;
- rays that cross a side of a gridded medium on their way: they end there (``LEFT_GRID``). Take a grid that reaches well beyond the path.

A search that needs more than ``homing.max_rays`` rays stops with an `AccuracyWarning`.

The settings are in ``defaults/raytrace.toml``, section ``[homing]``; those of the rays are in ``[ray3d]``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, Mode, RayPath, RayStatus
from ..errors import AccuracyWarning, ConfigError, ConvergenceError, GridError, InputError
from ..ionosphere.analytic import PerturbedMedium
from ..parameters import ParameterSet, default_parameters
from . import _geometry as geo
from ._steps import BoolArray
from .magnetoionic import equations_for
from .ray3d import Equations, Settings, Source, launch, trace_with

_DERIVATIVE_STEP_RAD = 1e-5  # moves a landing point by metres, a thousand times the error of the tracer
_MAX_CORRECTION_RAD = 0.035  # two steps of the default fan
_CUT = 0.25
_RATE_STEP = 0.01  # part of the first step in time over which the motion of a new ray is measured
_TRIES = 6  # corrections of a candidate that is close to the receiver but does not surround it
_MARGIN_DEG = 1e-6
_STRIP_DEG = 1e-3  # half width of the strip on the great circle
_DRIFT = 0.1  # sideways shift of a landing point per km of range as the elevation grows: 0.075 in a 20 percent wave of 200 km
# range won when a high ray comes e times closer to penetration: 74 km (Chapman layer, scale 50 km) to 139 km (parabola, 100 km)
_RANGE_PER_E_FOLD_KM = 200.0

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class HomedRay:
    """A ray that lands at the receiver."""

    elevation_deg: float
    """Launch elevation."""
    azimuth_deg: float
    """Launch azimuth, clockwise from north, 0 to 360."""
    miss_km: float
    """Distance along the ground between the landing point and the receiver."""
    ray: RayPath


@dataclass(frozen=True)
class _Search:
    """Settings of the search; ``defaults/raytrace.toml`` explains each."""

    min_elevation_deg: float
    max_elevation_deg: float
    elevation_step_deg: float
    plane_step_deg: float
    min_half_width_deg: float
    lateral_shift_km: float
    max_azimuth_step_deg: float
    min_azimuths: float
    gap_parts: float
    cell_parts: float
    finest_step_deg: float
    finest_tilted_step_deg: float
    linear_within_km: float
    max_gap_km: float
    max_rays: float
    extra_path_km: float
    tol_km: float
    max_iterations: float
    search_step_factor: float
    search_tol_factor: float
    search_every: float
    max_halvings: float
    max_change: float

    @classmethod
    def read(cls, params: ParameterSet, **arguments: float | None) -> _Search:
        """Take the values from ``params``; arguments that are not None win."""
        given = {k: float(v) for k, v in arguments.items() if v is not None}
        out = cls(**({f.name: params.number(f"homing.{f.name}") for f in fields(cls)} | given))
        for f in fields(cls):
            value = getattr(out, f.name)
            if not (np.isfinite(value) and (value > 0 or f.name.endswith("elevation_deg"))):
                error = InputError if f.name in given else ConfigError
                raise error(f"{f.name} must be positive, got {value}")
        if not out.min_elevation_deg < out.max_elevation_deg <= 90.0:  # noqa: PLR2004 - the zenith
            raise InputError(
                f"elevations must increase and end at most at 90, got {out.min_elevation_deg} to {out.max_elevation_deg}"
            )
        return out

    def half_width_deg(self, distance_km: float) -> float:
        """Half the width of the fan: large for a near receiver, where a small tilt of the layer changes the azimuth much."""
        if distance_km <= self.lateral_shift_km:
            return 180.0
        return max(float(np.degrees(np.arcsin(self.lateral_shift_km / distance_km))), self.min_half_width_deg)

    def first_parts(self, half_width_deg: float) -> tuple[int, int]:
        """Numbers of elevation and azimuth intervals of the first fan."""
        span = self.max_elevation_deg - self.min_elevation_deg
        n_az = max(int(self.min_azimuths) - 1, int(np.ceil(2 * half_width_deg / self.max_azimuth_step_deg)))
        return int(np.ceil(span / self.elevation_step_deg)), n_az


def declares_layers(medium: object) -> bool:
    """Whether every part of a medium can say where it is thin (`skymamba.contracts.ThinLayer`)."""
    if isinstance(medium, PerturbedMedium):
        return all(declares_layers(part) for part in (medium.background, *medium.structures))
    return hasattr(medium, "thin_layers")


class _Target:
    """Shoots rays and says where they land as seen from the receiver."""

    def __init__(
        self, medium: Medium, source: Source, rx: tuple[float, float], cfg: Settings, equations: type[Equations]
    ) -> None:
        self.medium, self.source, self.rx, self.cfg, self.equations = medium, source, rx, cfg, equations
        distance, bearing = geo.great_circle(source.lat_deg, source.lon_deg, *rx)
        self.distance_km, self.bearing_deg = float(distance), float(bearing)
        back = np.radians(geo.great_circle(*rx, source.lat_deg, source.lon_deg)[1])
        self.across = np.array([np.cos(back), -np.sin(back)])  # unit vector at the receiver (east, north) across the way to it
        self.rays = 0

    def for_search(self, search: _Search) -> _Target:
        """The same with the settings of the search."""
        steps = search.search_step_factor if declares_layers(self.medium) else 1.0
        cfg = replace(
            self.cfg,
            max_step_km=steps * self.cfg.max_step_km,
            max_height_step_km=steps * self.cfg.max_height_step_km,
            tol_km=search.search_tol_factor * self.cfg.tol_km,
            # a ray caught inside a layer would otherwise be followed to the end of its longest path
            max_path_km=min(self.cfg.max_path_km, self.distance_km + search.extra_path_km),
        )
        return _Target(self.medium, self.source, self.rx, cfg, self.equations)

    def shoot(self, direction: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Landing points of rays (n, 3): miss in km towards east and north of the receiver (n, 2), and position (n, 2) in degrees.

        NaN for a ray that does not land, or that a transmitter on the ground aims into it.
        """
        self.rays += len(direction)
        ends = launch(self.medium, self.source, direction, self.cfg, equations=self.equations).ends
        landed = ends.has(RayStatus.GROUND) & ((direction[:, 2] > 0) | (self.source.alt_km > 0))
        lat, lon, _ = geo.to_spherical(ends.state[:, :3], self.source.lon_deg)
        miss = np.where(landed[:, None], self.miss(lat, lon), np.nan)
        return miss, np.stack([lat, lon], axis=-1)

    def miss(self, lat_deg: FloatArray, lon_deg: FloatArray) -> FloatArray:
        """Vector along the ground from the receiver to points, km (east, north)."""
        d, b = geo.great_circle(*self.rx, lat_deg, lon_deg)
        return np.stack([d * np.sin(np.radians(b)), d * np.cos(np.radians(b))], axis=-1)


@dataclass(frozen=True)
class _Cells:
    """Rectangles of launch angles with the landing points of their corners; corner ``[i, j]`` has the i-th elevation, j-th azimuth."""

    el: FloatArray
    """Lower and upper elevation, (n, 2)."""
    az: FloatArray
    """The same for the azimuth."""
    miss: FloatArray
    """Miss of the corners, km (n, 2, 2, 2), the last axis east and north; NaN where the ray does not land."""
    short: FloatArray
    """How far beyond the receiver the corners land along their azimuth (n, 2, 2), negative for short of it."""
    bend_km: FloatArray
    """How far landing points inside may lie from linear interpolation in elevation and in azimuth (n, 2); infinite if not known."""
    plane: BoolArray
    """Cells of the narrow strip on the great circle (n), which are cut in elevation only."""

    def pick(self, which: BoolArray) -> _Cells:
        return _Cells(*(getattr(self, f.name)[which] for f in fields(self)))

    @staticmethod
    def join(parts: list[_Cells]) -> _Cells:
        return _Cells(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(_Cells)))

    def triangles(self) -> list[tuple[FloatArray, FloatArray, FloatArray]]:
        """The landing points as two triangles that share a diagonal."""
        m = self.miss
        return [(m[:, 0, 0], m[:, 1, 0], m[:, 0, 1]), (m[:, 1, 1], m[:, 0, 1], m[:, 1, 0])]

    def distance_km(self) -> FloatArray:
        """Distance from the receiver to the figure of the landing points; NaN if a corner does not land."""
        return np.minimum(*(_distance_to_triangle(*t) for t in self.triangles()))

    def size_km(self) -> FloatArray:
        """Longest distance between corners of the figure."""
        m = self.miss.reshape(-1, 4, 2)
        return np.asarray(np.linalg.norm(m[:, :, None] - m[:, None], axis=-1).max(axis=(1, 2)))


class _Mesh:
    """The search for cells of launch angles that hold a ray to the receiver."""

    def __init__(self, target: _Target, search: _Search, half_width_deg: float) -> None:
        self.target, self.search = target, search
        whole = np.array([[search.min_elevation_deg, search.max_elevation_deg]])
        az = target.bearing_deg + np.array([[-half_width_deg, half_width_deg]])
        strip = target.bearing_deg + np.array([[-_STRIP_DEG, _STRIP_DEG]])
        blank = np.full((1, 2, 2, 2), np.nan)
        fan = _Cells(whole, az, blank, blank[..., 0], np.full((1, 2), np.inf), np.array([False]))
        plane = _Cells(whole, strip, blank, blank[..., 0], np.array([[np.inf, 0.0]]), np.array([True]))
        n_el, n_az = search.first_parts(half_width_deg)
        first = self._cut([(fan, n_el, n_az), (plane, int(np.ceil(n_el * search.elevation_step_deg / search.plane_step_deg)), 1)])
        self.first_width = 2 * half_width_deg / n_az
        # look into each cell at least once
        self.cells = replace(first, bend_km=np.where(first.plane[:, None], [np.inf, 0.0], np.inf))

    def run(self) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Refine until every cell is empty or gives candidates: directions (n, 3), size in rad, and whether they surround the receiver."""
        done = []
        while True:
            near, parts = self._sort()
            cut = parts.max(axis=1) > 1
            done.append(self._candidates(self.cells.pick(near & ~cut)))
            if not cut.any():
                break
            if self.target.rays > self.search.max_rays:
                text = f"homing stopped after {self.target.rays} rays (homing.max_rays) with {cut.sum()} cells left"
                warnings.warn(f"{text}: rays may be missing", AccuracyWarning, stacklevel=4)
                break
            kinds = np.unique(parts[cut], axis=0)
            self.cells = self._cut([(self.cells.pick(np.all(parts == k, axis=1)), int(k[0]), int(k[1])) for k in kinds])
        start, size, around = (np.concatenate(v) for v in zip(*done, strict=True))
        return start, size, around

    def _sort(self) -> tuple[BoolArray, IntArray]:
        """Which cells may hold the receiver, and into how many parts to cut each cell in elevation and azimuth (n, 2)."""
        c, s = self.cells, self.search
        height = np.diff(c.el)[:, 0]
        width = np.diff(c.az)[:, 0]
        gap = self._gaps()
        landed = np.isfinite(c.short).all(axis=(1, 2))
        # the end of the landing points may also pass between the two azimuths, unseen along either of them
        beside = np.any(np.isnan(c.short[:, :, ::-1]) & (c.short < 0), axis=(1, 2))
        any_gap = gap.any(axis=1) | beside
        with np.errstate(invalid="ignore"):
            near = landed & ~any_gap & (c.distance_km() <= np.minimum(c.bend_km.sum(axis=1), c.size_km()))
            # an edge of the landing points next to the receiver; what a cell can reach shrinks with it
            reach = s.max_gap_km * height / s.elevation_step_deg
            edge = ~landed & ~any_gap & np.any(np.linalg.norm(c.miss, axis=-1) < reach[:, None, None], axis=(1, 2))
        curved = near[:, None] & (c.bend_km > s.linear_within_km) | edge[:, None]
        # following a curve in both angles costs many cells: it ends earlier
        finest = np.where(curved[:, 1], s.finest_tilted_step_deg, s.finest_step_deg)
        curved &= np.stack([height, width * np.cos(np.radians(c.el[:, 0]))], axis=1) > finest[:, None]
        parts = np.where(curved, int(s.cell_parts), 1)

        parts[c.plane & (parts[:, 0] > 1), 0] = int(s.gap_parts)  # a strip costs little

        # a gap at the same elevations for both azimuths is cut in elevation; one that runs across the cell is followed in both angles
        whole = c.plane | (width > 0.99 * self.first_width)
        level = gap.all(axis=1)
        aimed = any_gap & self._towards_receiver(width)
        parts[aimed & level & whole & self._within_reach(height, s.finest_step_deg), 0] = int(s.gap_parts)
        follow = aimed & self._within_reach(height, s.finest_tilted_step_deg)
        parts[follow & level & ~whole, 0] = int(s.cell_parts)
        parts[follow & ~level & ~c.plane & (width > s.finest_tilted_step_deg), 1] = int(s.cell_parts)
        return near, parts

    def _gaps(self) -> BoolArray:
        """For both azimuths of each cell (n, 2): the range jumps past the receiver, or ends short of it."""
        low, high = self.cells.short[:, 0], self.cells.short[:, 1]
        with np.errstate(invalid="ignore"):
            # the range grows without limit towards penetration: a ray that lands short may have a longer neighbour
            end = (np.isnan(low) & (high < 0)) | (np.isnan(high) & (low < 0))
            jump = (low * high <= 0) & (np.abs(low - high) > self.search.max_gap_km)
        return np.asarray(end | jump)

    def _within_reach(self, height_deg: FloatArray, finest_deg: float) -> BoolArray:
        """Cells in which a ray may still land as far as the receiver when they are cut down to the finest step.

        Towards penetration the range grows with the logarithm of the angle that is left.
        """
        missing = np.nanmin(np.abs(self.cells.short), axis=(1, 2), initial=np.inf)
        growth = np.log(np.maximum(height_deg / finest_deg, 1.0))
        return np.asarray((height_deg > finest_deg) & (missing <= self.search.max_gap_km + _RANGE_PER_E_FOLD_KM * growth))

    def _towards_receiver(self, width_deg: FloatArray) -> BoolArray:
        """Cells whose rays could pass the receiver closely if they went further, judged by where the corners land beside its bearing."""
        t = self.target
        if t.distance_km <= self.search.lateral_shift_km:
            return np.ones(len(width_deg), dtype=bool)  # too near for a bearing to mean much
        aside = (self.cells.miss @ t.across).reshape(-1, 4)
        reach = np.radians(width_deg) * t.distance_km + _DRIFT * np.nanmax(np.abs(self.cells.short), axis=(1, 2), initial=0.0)
        return np.asarray(
            (np.nanmin(aside, axis=1, initial=np.inf) <= reach) & (np.nanmax(aside, axis=1, initial=-np.inf) >= -reach)
        )

    def _cut(self, jobs: list[tuple[_Cells, int, int]]) -> _Cells:
        """Cut groups of cells into parts in elevation and azimuth. Rays shared by neighbours are traced once."""
        angles = [_lattice(c.el, c.az, i, j) for c, i, j in jobs]
        flat = np.concatenate([a.reshape(-1, 2) for a in angles])
        once, back = np.unique(np.round(flat, 11), axis=0, return_inverse=True)
        miss, land = self._shoot(once)
        short = self._beyond_receiver(once[:, 1], miss, land)
        back = back.reshape(-1)
        out, first = [], 0
        for a, (cells, _, _) in zip(angles, jobs, strict=True):
            here = back[first : first + a[..., 0].size].reshape(a.shape[:-1])
            first += here.size
            out.append(_children(a, miss[here], short[here], cells))
        return _Cells.join(out)

    def _shoot(self, angles: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Landing points for elevations and azimuths (n, 2). The two sides of the strip on the great circle share one ray.

        The strip is so narrow that turning the landing point about the transmitter is as good as another ray.
        """
        t = self.target
        aside = angles[:, 1] - t.bearing_deg
        strip = np.isclose(np.abs(aside), _STRIP_DEG, rtol=1e-6)
        middle = np.column_stack([angles[:, 0], np.where(strip, t.bearing_deg, angles[:, 1])])
        once, back = np.unique(middle, axis=0, return_inverse=True)
        miss, land = (v[back.reshape(-1)] for v in t.shoot(geo.direction_enu(once[:, 0], once[:, 1])))
        if strip.any():
            at = (t.source.lat_deg, t.source.lon_deg)
            d, b = geo.great_circle(*at, land[strip, 0], land[strip, 1])
            land[strip] = np.stack(geo.destination(*at, d, b + aside[strip]), axis=-1)
            miss[strip] = np.where(np.isfinite(miss[strip]), t.miss(land[strip, 0], land[strip, 1]), np.nan)
        return miss, land

    def _beyond_receiver(self, az: FloatArray, miss: FloatArray, land: FloatArray) -> FloatArray:
        """Distance along the launch azimuth from where the ray passes the receiver to where it lands."""
        s, t = self.target.source, self.target
        d, b = geo.great_circle(s.lat_deg, s.lon_deg, land[:, 0], land[:, 1])
        along = np.where(np.isfinite(miss[:, 0]), d, np.nan) * np.cos(np.radians(b - az))
        return np.asarray(along - t.distance_km * np.cos(np.radians(az - t.bearing_deg)))

    @staticmethod
    def _candidates(cells: _Cells) -> tuple[FloatArray, FloatArray, BoolArray]:
        """First guesses: the interpolated direction in each triangle around the receiver, or the middle of a cell that has none."""
        aim = geo.direction_enu(cells.el[:, :, None], cells.az[:, None, :])
        found, sizes = [], []
        size = np.radians(np.diff(cells.el)[:, 0])
        around = np.zeros(len(size), dtype=bool)
        corners = ((aim[:, 0, 0], aim[:, 1, 0], aim[:, 0, 1]), (aim[:, 1, 1], aim[:, 0, 1], aim[:, 1, 0]))
        for landing, launch_ in zip(cells.triangles(), corners, strict=True):
            weight = _weights(*landing)
            hit = np.all(weight >= -1e-9, axis=-1)  # noqa: PLR2004 - a solution on an edge belongs to both sides
            found.append(np.einsum("ni,inj->nj", weight[hit], np.stack(launch_)[:, hit]))
            sizes.append(size[hit])
            around |= hit
        n = sum(len(f) for f in found)
        found.append(aim[~around].mean(axis=(1, 2)))
        sizes.append(size[~around])
        d = np.concatenate(found)
        return np.asarray(d / np.linalg.norm(d, axis=1, keepdims=True)), np.concatenate(sizes), np.arange(len(d)) < n


def _lattice(el: FloatArray, az: FloatArray, n_el: int, n_az: int) -> FloatArray:
    """Launch angles (cell, n_el + 1, n_az + 1, 2) that cut each cell into equal parts; the limits come back unchanged."""
    s, t = np.linspace(0, 1, n_el + 1), np.linspace(0, 1, n_az + 1)
    e, a = el[:, :1] * (1 - s) + el[:, 1:] * s, az[:, :1] * (1 - t) + az[:, 1:] * t
    shape = (len(el), n_el + 1, n_az + 1)
    return np.stack([np.broadcast_to(e[:, :, None], shape), np.broadcast_to(a[:, None, :], shape)], axis=-1)


def _children(angles: FloatArray, miss: FloatArray, short: FloatArray, cells: _Cells) -> _Cells:
    """The parts of cells that were cut on a lattice."""
    n_el, n_az = angles.shape[1] - 1, angles.shape[2] - 1

    def corners(v: FloatArray) -> FloatArray:
        four = [[v[:, i : n_el + i, j : n_az + j] for j in (0, 1)] for i in (0, 1)]
        stacked = np.stack([np.stack(row, axis=3) for row in four], axis=3)  # cell, el, az, 2, 2, ...
        return stacked.reshape(-1, 2, 2, *v.shape[3:])

    a, bend_km = corners(angles), cells.bend_km
    in_el = _bend(miss) if n_el > 1 else np.broadcast_to(bend_km[:, 0, None, None], (len(miss), 1, n_az + 1))
    in_az = (
        _bend(miss.swapaxes(1, 2)).swapaxes(1, 2)
        if n_az > 1
        else np.broadcast_to(bend_km[:, 1, None, None], (len(miss), n_el + 1, 1))
    )
    bend = np.stack([np.maximum(in_el[:, :, :-1], in_el[:, :, 1:]), np.maximum(in_az[:, :-1], in_az[:, 1:])], axis=-1)
    return _Cells(
        a[:, :, 0, 0], a[:, 0, :, 1], corners(miss), corners(short), bend.reshape(-1, 2), np.repeat(cells.plane, n_el * n_az)
    )


def _bend(v: FloatArray) -> FloatArray:
    """Distance from linear interpolation in each interval of the second axis of ``v`` (cell, n, m, 2), from its neighbours.

    The middle of a parabola is an eighth of the second difference away from the chord; twice that, for what is not a parabola.
    Infinite where neither neighbour lands.
    """
    second = np.linalg.norm(v[:, :-2] - 2 * v[:, 1:-1] + v[:, 2:], axis=-1) / 4.0
    none = np.full_like(second[:, :1], np.nan)
    both = np.fmax(np.concatenate([none, second], axis=1), np.concatenate([second, none], axis=1))
    return np.where(np.isnan(both), np.inf, both)


def _weights(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    """Barycentric coordinates of the origin in triangles of points in the plane (NaN for a flat triangle)."""

    def cross(u: FloatArray, v: FloatArray) -> FloatArray:
        return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([cross(b, c), cross(c, a), cross(a, b)], axis=-1) / cross(b - a, c - a)[..., None]


def _distance_to_triangle(a: FloatArray, b: FloatArray, c: FloatArray) -> FloatArray:
    """Distance from the origin to triangles of points in the plane, 0 inside."""

    def to_side(u: FloatArray, v: FloatArray) -> FloatArray:
        w = v - u
        t = np.clip(-np.sum(u * w, axis=-1) / np.maximum(np.sum(w * w, axis=-1), 1e-300), 0.0, 1.0)
        return np.asarray(np.linalg.norm(u + t[..., None] * w, axis=-1))

    out = np.minimum(np.minimum(to_side(a, b), to_side(b, c)), to_side(c, a))
    return np.where(np.all(_weights(a, b, c) >= 0, axis=-1), 0.0, out)


def _tangents(d: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Two unit vectors at right angles to each direction and to each other (regular at the zenith)."""
    e1 = np.stack([d[:, 1], -d[:, 0], np.zeros(len(d))], axis=-1)
    length = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = np.where(length > 0, e1 / np.where(length > 0, length, 1.0), [1.0, 0.0, 0.0])
    return e1, np.cross(d, e1)


def _turned(d: FloatArray, angles: FloatArray) -> FloatArray:
    """Turn directions by small angles (n, 2) along their tangents."""
    e1, e2 = _tangents(d)
    new = d + angles[:, :1] * e1 + angles[:, 1:] * e2
    return np.asarray(new / np.linalg.norm(new, axis=1, keepdims=True))


def _newton_step(miss: FloatArray, jac: FloatArray) -> FloatArray:
    """Correction (n, 2) in rad that cancels the miss to first order, of limited size (none where the derivative vanishes)."""
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    det = np.where(det == 0, np.inf, det)
    step = np.stack(
        [
            (jac[:, 0, 1] * miss[:, 1] - jac[:, 1, 1] * miss[:, 0]) / det,
            (jac[:, 1, 0] * miss[:, 0] - jac[:, 0, 0] * miss[:, 1]) / det,
        ],
        axis=-1,
    )
    size = np.linalg.norm(step, axis=1, keepdims=True)
    return np.asarray(step * np.minimum(1.0, _MAX_CORRECTION_RAD / np.maximum(size, _MAX_CORRECTION_RAD)))


@dataclass
class _Solutions:
    direction: FloatArray
    miss_km: FloatArray
    spread_rad: FloatArray
    """Change of direction that moves the landing point by the tolerance."""
    around: BoolArray
    """Candidates whose neighbours land all round the receiver: these should converge."""
    first_slope: FloatArray
    """Derivative of the landing point with the direction at the start (n, 2, 3), km."""
    slope: FloatArray
    """The same at the solution."""
    turn_s: FloatArray
    """Change of the direction with time (n, 3), 1/s; zero if not known."""

    def pick(self, which: npt.NDArray[Any]) -> _Solutions:
        return _Solutions(*(getattr(self, f.name)[which] for f in fields(self)))

    @staticmethod
    def join(parts: list[_Solutions]) -> _Solutions:
        return _Solutions(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(_Solutions)))


def _slope(direction: FloatArray, jac: FloatArray) -> FloatArray:
    """Derivatives along the two tangents, as derivatives with the vector: free of the choice of tangents."""
    return np.asarray(jac @ np.stack(_tangents(direction), axis=1))


def _turn(quick: _Target, solved: _Solutions, step_s: float) -> FloatArray:
    """Change of the directions of solutions with time, from the shift of their landing points within ``step_s``."""
    later = _Target(
        quick.medium, replace(quick.source, time_s=quick.source.time_s + step_s), quick.rx, quick.cfg, quick.equations
    )
    shift = (later.shoot(solved.direction)[0] - quick.shoot(solved.direction)[0]) / step_s
    across = np.stack(_tangents(solved.direction), axis=-1)
    turn = -np.einsum("nij,njk,nk->ni", across, np.linalg.pinv(np.nan_to_num(solved.slope @ across)), shift)
    return np.asarray(np.nan_to_num(turn))


def _change(old: FloatArray, new: FloatArray, direction: FloatArray) -> FloatArray:
    """Relative change of the derivative of the landing point (n). Below 1 it cannot have been singular on the way."""
    across = np.stack(_tangents(direction), axis=-1)
    a, b = old @ across, new @ across
    det = a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]
    regular = np.isfinite(b).all(axis=(1, 2)) & np.isfinite(det) & (det != 0)
    out = np.full(len(a), np.inf)
    out[regular] = np.linalg.norm(np.linalg.solve(a[regular], b[regular]) - np.eye(2), ord=2, axis=(1, 2))
    return out


def _solve(target: _Target, start: FloatArray, size: FloatArray, around: BoolArray, search: _Search) -> _Solutions:
    """Correct the candidates together until each misses by less than the tolerance or the iterations run out."""
    n, tol_km = len(start), search.tol_km
    best, trial = start.copy(), start.copy()
    miss, step = np.full((n, 2), np.inf), np.zeros((n, 2))
    jac = np.zeros((n, 2, 2))
    first = np.full((n, 2, 3), np.nan)
    delta = np.minimum(_DERIVATIVE_STEP_RAD, 0.1 * size)
    todo = np.arange(n)
    for i_round in range(int(search.max_iterations)):
        d, h = trial[todo], delta[todo, None]
        zero = np.zeros_like(h)
        fan = np.concatenate([d, _turned(d, np.hstack([h, zero])), _turned(d, np.hstack([zero, h]))])
        m0, m1, m2 = np.split(target.shoot(fan)[0], 3)
        better = np.isfinite(m0 + m1 + m2).all(axis=1) & (
            np.linalg.norm(np.nan_to_num(m0), axis=1) < np.linalg.norm(miss[todo], axis=1)
        )
        i = todo[better]
        best[i], miss[i] = trial[i], m0[better]
        jac[i] = np.stack([m1 - m0, m2 - m0], axis=-1)[better] / delta[i, None, None]
        step[i] = _newton_step(miss[i], jac[i])
        if i_round == 0:
            first[i] = _slope(best[i], jac[i])
        step[todo[~better]] *= _CUT
        todo = todo[(np.linalg.norm(miss[todo], axis=1) > tol_km) & (around[todo] | (i_round + 1 < _TRIES))]
        if not todo.size:
            break
        trial[todo] = _turned(best[todo], step[todo])
    weakest = np.linalg.svd(jac, compute_uv=False)[:, -1]
    spread, slope = tol_km / np.maximum(weakest, tol_km), _slope(best, jac)
    size_km, good = np.linalg.norm(miss, axis=1), np.linalg.norm(miss, axis=1) <= tol_km
    best[good] = _turned(best[good], step[good])  # the last correction is known: it takes the miss far below the tolerance
    return _Solutions(best, size_km, spread, around, first, slope, np.zeros((n, 3)))


def _distinct(s: _Solutions, tol_km: float) -> IntArray:
    """Indices of the solutions within tolerance, each once: two are the same if both ends of the error bar touch."""
    kept: list[int] = []
    for i in np.flatnonzero(s.miss_km <= tol_km):
        apart = [np.linalg.norm(s.direction[i] - s.direction[k]) > 2 * (s.spread_rad[i] + s.spread_rad[k]) for k in kept]
        if all(apart):
            kept.append(int(i))
    return np.array(kept, dtype=np.int64)


@dataclass(frozen=True)
class _Link:
    """What stays the same when a link is searched at several times."""

    medium: Medium
    source: Source
    rx: tuple[float, float]
    cfg: Settings
    equations: type[Equations]
    search: _Search
    half_width_deg: float
    params: ParameterSet

    def at(self, time_s: float) -> _Target:
        """The target at another time, with the full accuracy."""
        if not np.isfinite(self.medium.state(*self.rx, 0.0, float(time_s)).ne_m3):
            raise GridError(f"the receiver {self.rx} at time_s = {time_s:g} is outside the medium: no ray can be followed to it")
        return _Target(self.medium, replace(self.source, time_s=float(time_s)), self.rx, self.cfg, self.equations)

    def inside(self, direction: FloatArray, bearing_deg: float) -> BoolArray:
        """Directions within the limits of the fan."""
        el, az = geo.elevation_azimuth_deg(direction)
        aside = np.abs((az - bearing_deg + 180.0) % 360.0 - 180.0)
        s = self.search
        within = (el >= s.min_elevation_deg - _MARGIN_DEG) & (el <= s.max_elevation_deg + _MARGIN_DEG)
        return np.asarray(within & (aside <= self.half_width_deg + _MARGIN_DEG))


def _link(  # noqa: PLR0913 - every argument after the frequency is a keyword
    medium: Medium,
    freq_hz: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    rx_lat_deg: float,
    rx_lon_deg: float,
    tx_alt_km: float = 0.0,
    time_s: float = 0.0,
    mode: Mode = Mode.ISOTROPIC,
    min_elevation_deg: float | None = None,
    max_elevation_deg: float | None = None,
    elevation_step_deg: float | None = None,
    azimuth_half_width_deg: float | None = None,
    tol_km: float | None = None,
    params: ParameterSet | None = None,
) -> _Link:
    """Check the arguments of `home`."""
    params = default_parameters() if params is None else params
    if azimuth_half_width_deg is not None and not 0 < azimuth_half_width_deg <= 180.0:  # noqa: PLR2004 - half a circle
        raise InputError(f"azimuth_half_width_deg must be above 0 and at most 180, got {azimuth_half_width_deg}")
    if not (abs(rx_lat_deg) <= 90.0 and np.isfinite(rx_lon_deg)):  # noqa: PLR2004 - a latitude
        raise InputError(f"bad receiver position ({rx_lat_deg}, {rx_lon_deg})")
    search = _Search.read(
        params,
        min_elevation_deg=-90.0 if min_elevation_deg is None and tx_alt_km > 0 else min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        elevation_step_deg=elevation_step_deg,
        tol_km=tol_km,
    )
    if tx_alt_km == 0 and search.min_elevation_deg <= 0:
        raise InputError("min_elevation_deg must be above 0 for a transmitter on the ground")
    source = Source(float(freq_hz), float(tx_lat_deg), float(tx_lon_deg), float(tx_alt_km), float(time_s))
    cfg, rx = Settings.read(params), (float(rx_lat_deg), float(rx_lon_deg))
    distance = float(geo.great_circle(source.lat_deg, source.lon_deg, *rx)[0])
    half = search.half_width_deg(distance) if azimuth_half_width_deg is None else float(azimuth_half_width_deg)
    return _Link(medium, source, rx, cfg, equations_for(mode), search, half, params)


def _find(link: _Link, time_s: float, strict: bool) -> tuple[_Solutions, list[HomedRay]]:
    """The full search at one time."""
    target = link.at(time_s)
    quick = target.for_search(link.search)
    start, size, around = _Mesh(quick, link.search, link.half_width_deg).run()
    if not len(start):
        return _solve(quick, start, size, around, link.search), []
    solved = _solve(quick, start, size, around, link.search)
    tol = link.search.tol_km
    lost = solved.around & ~(solved.miss_km <= tol) & np.isfinite(solved.direction).all(axis=1)
    kept = _distinct(solved, tol)
    return _confirm(link, target, _Solutions.join([solved.pick(kept), solved.pick(lost)]), strict)


def _confirm(link: _Link, target: _Target, solved: _Solutions, strict: bool) -> tuple[_Solutions, list[HomedRay]]:
    """Trace solutions of the search with the full accuracy, and correct those that miss."""
    tol = link.search.tol_km
    rays = _trace_found(target, solved.direction, link.params)
    wrong = np.array([not r.miss_km <= tol for r in rays], dtype=bool) | ~(solved.miss_km <= tol)
    if wrong.any():
        again = solved.pick(wrong)
        better = _solve(target, again.direction, again.spread_rad, np.ones(len(again.direction), dtype=bool), link.search)
        _report(better, tol, strict)
        better = better.pick(better.miss_km <= tol)
        rays = [r for r, w in zip(rays, wrong, strict=True) if not w] + _trace_found(target, better.direction, link.params)
        solved = _Solutions.join([solved.pick(~wrong), better])
    solved = replace(solved, miss_km=np.array([r.miss_km for r in rays], dtype=float))
    kept = _distinct(replace(solved, miss_km=np.minimum(solved.miss_km, tol)), tol)
    order = kept[np.argsort([rays[i].elevation_deg for i in kept], kind="stable")] if len(kept) else kept
    return solved.pick(order), [rays[i] for i in order]


def home(  # noqa: PLR0913 - every argument after the frequency is a keyword
    medium: Medium,
    freq_hz: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    rx_lat_deg: float,
    rx_lon_deg: float,
    tx_alt_km: float = 0.0,
    time_s: float = 0.0,
    mode: Mode = Mode.ISOTROPIC,
    min_elevation_deg: float | None = None,
    max_elevation_deg: float | None = None,
    elevation_step_deg: float | None = None,
    azimuth_half_width_deg: float | None = None,
    tol_km: float | None = None,
    strict: bool = False,
    params: ParameterSet | None = None,
) -> list[HomedRay]:
    """Find the single-hop rays from a transmitter to a receiver on the ground.

    From a transmitter above the ground the rays that go down count as well, such as the direct ray.

    Parameters
    ----------
    medium, freq_hz, tx_lat_deg, tx_lon_deg, tx_alt_km, time_s
        As in `skymamba.raytrace.ray3d.trace`.
    rx_lat_deg, rx_lon_deg
        Receiver, on the ground.
    mode
        ISOTROPIC for the rays of `skymamba.raytrace.ray3d`, O or X for those of `skymamba.raytrace.magnetoionic`.
    min_elevation_deg, max_elevation_deg, elevation_step_deg
        First fan (None: the settings in ``[homing]``, but down to -90 from a transmitter above the ground).
    azimuth_half_width_deg
        The fan covers this much on each side of the great circle. None: the angle under which a sideways shift of
        ``homing.lateral_shift_km`` is seen, at least ``homing.min_half_width_deg``, and all round for a receiver nearer than the shift.
    tol_km
        Largest miss accepted (None: ``homing.tol_km``).
    strict
        Raise `ConvergenceError` when a candidate does not converge, instead of giving an `AccuracyWarning`.
    params
        Settings (None: the shipped ones). Arguments win over them.

    Returns
    -------
    list of HomedRay
        In order of elevation. Empty if no ray reaches the receiver: a skip zone is an answer, not an error. A transmitter or receiver
        outside the medium is an error (`GridError`).

    Notes
    -----
    The limits of the search are listed at the top of this module. A ray whose group path exceeds the distance by more than
    ``homing.extra_path_km`` is not followed.
    """
    link = _link(
        medium,
        freq_hz,
        tx_lat_deg=tx_lat_deg,
        tx_lon_deg=tx_lon_deg,
        rx_lat_deg=rx_lat_deg,
        rx_lon_deg=rx_lon_deg,
        tx_alt_km=tx_alt_km,
        time_s=time_s,
        mode=mode,
        min_elevation_deg=min_elevation_deg,
        max_elevation_deg=max_elevation_deg,
        elevation_step_deg=elevation_step_deg,
        azimuth_half_width_deg=azimuth_half_width_deg,
        tol_km=tol_km,
        params=params,
    )
    solved, rays = _find(link, time_s, strict)
    inside = link.inside(solved.direction, link.at(time_s).bearing_deg)
    return [r for r, ok in zip(rays, inside, strict=True) if ok]


def _report(solved: _Solutions, tol_km: float, strict: bool) -> None:
    """Say which candidates did not converge."""
    bad = np.flatnonzero(solved.around & ~(solved.miss_km <= tol_km))
    if not bad.size:
        return
    el, az = geo.elevation_azimuth_deg(solved.direction[bad])
    each = ", ".join(f"({e:.3f}, {a:.3f}): {m:.3g} km" for e, a, m in zip(el, az, solved.miss_km[bad], strict=True))
    text = (
        f"{bad.size} of {solved.around.sum()} candidates did not converge to {tol_km} km; (elevation, azimuth) and miss: {each}"
    )
    if strict:
        raise ConvergenceError(text)
    warnings.warn(text, AccuracyWarning, stacklevel=3)


def _trace_found(target: _Target, direction: FloatArray, params: ParameterSet) -> list[HomedRay]:
    """Trace the solutions with the settings of ``[ray3d]``, keeping their paths."""
    el, az = geo.elevation_azimuth_deg(direction)
    rays = trace_with(target.equations, target.medium, target.source, el, az, target.cfg, None, params)
    miss = [float(np.linalg.norm(target.miss(r.lat_deg[-1], r.lon_deg[-1]))) if r.landed else np.inf for r in rays]
    return [HomedRay(r.meta["elevation_deg"], r.meta["azimuth_deg"], m, r) for r, m in zip(rays, miss, strict=True)]


@dataclass(frozen=True)
class FollowedRay:
    """One ray between two places as time goes on."""

    times_s: FloatArray
    """Times at which it exists: the first is the one at which it was found."""
    rays: list[HomedRay]
    """The ray at each of these times."""
    ended_s: float | None
    """First of the times asked for to which it could not be followed; None if it lasts to the end.

    Mostly it has ceased to exist, at the skip distance or another caustic. A high ray close to penetration may still be there: it lands at
    the receiver only from a very small range of elevations, which changes fast, and `home` can miss it as well.
    """


@dataclass
class _Track:
    times: list[float]
    rays: list[HomedRay]
    ended_s: float | None = None


def _carry(link: _Link, old: _Solutions, t0: float, t1: float, halvings: int) -> tuple[_Solutions, BoolArray]:
    """The same rays at another time, and which of the old ones still exist."""
    target, tol = link.at(t1), link.search.tol_km
    start = old.direction + (t1 - t0) * old.turn_s
    start = start / np.linalg.norm(start, axis=1, keepdims=True)
    new = _solve(target.for_search(link.search), start, old.spread_rad, np.zeros(len(start), dtype=bool), link.search)
    new.turn_s[:] = (new.direction - old.direction) / (t1 - t0) if t1 != t0 else old.turn_s
    change = np.maximum(_change(old.slope, new.first_slope, old.direction), _change(new.first_slope, new.slope, old.direction))
    alive = (new.miss_km <= tol) & (change <= link.search.max_change)
    gone = np.flatnonzero(~alive)
    if gone.size and halvings:
        middle = 0.5 * (t0 + t1)
        half, first = _carry(link, old.pick(gone), t0, middle, halvings - 1)
        if first.any():
            rest, second = _carry(link, half, middle, t1, halvings - 1)
            back = gone[np.flatnonzero(first)[second]]
            for f in fields(rest):
                getattr(new, f.name)[back] = getattr(rest, f.name)
            alive[back] = True
    return new.pick(alive), alive


def _trace_followed(link: _Link, time_s: float, state: _Solutions) -> list[HomedRay]:
    """The followed rays with the full accuracy. The longer steps of the search may miss by a little: those are corrected."""
    if not len(state.direction):
        return []
    target = link.at(time_s)
    rays = _trace_found(target, state.direction, link.params)
    poor = np.array([k for k, r in enumerate(rays) if not r.miss_km <= link.search.tol_km], dtype=np.int64)
    if poor.size:
        fine = _solve(target, state.direction[poor], state.spread_rad[poor], np.ones(poor.size, dtype=bool), link.search)
        _report(fine, link.search.tol_km, strict=False)
        state.direction[poor] = fine.direction
        for k, ray in zip(poor, _trace_found(target, fine.direction, link.params), strict=True):
            rays[k] = ray
    return rays


def follow(
    medium: Medium,
    freq_hz: float,
    times_s: npt.ArrayLike,
    *,
    search_every: int | None = None,
    strict: bool = False,
    params: ParameterSet | None = None,
    **options: Any,
) -> list[FollowedRay]:
    """Follow the rays between two places through a series of times.

    The first time is searched as in `home`. From then on each ray is found by Newton's method from its last direction, which takes a
    fraction of the time. Every ``search_every``-th time is searched in full again: only there can new rays appear.

    **When a ray ends.** Two rays of a link differ in the sign or the size of the derivative of the landing point with the launch angles.
    Where they meet, at the skip distance or another caustic, the derivative is singular, and both cease to exist. The direction at the
    next time is therefore predicted from the motion of the ray so far, and a step in time is accepted only if the derivative at the
    predicted direction and at the one found differ from the last by less than half (``homing.max_change``). Otherwise the step in time is
    halved. If 1/64 of the step (``homing.max_halvings``) is not accepted either, the ray is given up. It is not replaced by another one.

    Parameters
    ----------
    medium, freq_hz
        As in `home`.
    times_s
        Times in the order in which they are to be followed.
    search_every
        Full search at every so many times (None: ``homing.search_every``); 0 for the first time only.
    strict, params
        As in `home`.
    options
        The other arguments of `home`: the two places, ``mode`` and the fan. A followed ray may leave the fan.

    Returns
    -------
    list of FollowedRay
        In the order in which they were found.
    """
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)):
        raise InputError("times_s must be a list of at least one finite time")
    if "time_s" in options:
        raise InputError("follow takes times_s, not time_s")
    link = _link(medium, freq_hz, params=params, **options)
    every = int(link.search.search_every) if search_every is None else search_every
    if every < 0:
        raise InputError(f"search_every must not be negative, got {search_every}")
    tracks: list[_Track] = []
    live: list[_Track] = []
    nothing = np.zeros((0, 3))
    state = _solve(link.at(float(times[0])), nothing, nothing[:, 0], nothing[:, 0] > 0, link.search)
    for i, t in enumerate(times):
        if live:
            state, alive = _carry(link, state, float(times[i - 1]), float(t), int(link.search.max_halvings))
            for track in (v for v, ok in zip(live, alive, strict=True) if not ok):
                track.ended_s = float(t)
            live = [v for v, ok in zip(live, alive, strict=True) if ok]
        if i == 0 or (every and i % every == 0):
            fresh, _ = _find(link, float(t), strict)
            fresh = fresh.pick(link.inside(fresh.direction, link.at(float(t)).bearing_deg))
            both = _Solutions.join([state, fresh])
            new = np.array([k for k in _distinct(both, link.search.tol_km) if k >= len(live)], dtype=np.int64)
            if len(new) and i + 1 < times.size and times[i + 1] != t:
                quick = link.at(float(t)).for_search(link.search)
                both.turn_s[new] = _turn(quick, both.pick(new), _RATE_STEP * float(times[i + 1] - t))
            started = [_Track([], []) for _ in new]
            state = both.pick(np.concatenate([np.arange(len(live)), new]))
            live, tracks = live + started, tracks + started
        for track, ray in zip(live, _trace_followed(link, float(t), state), strict=True):
            track.times.append(float(t))
            track.rays.append(ray)
    return [FollowedRay(np.array(v.times), v.rays, v.ended_s) for v in tracks]


__all__ = ["FollowedRay", "HomedRay", "follow", "home"]
