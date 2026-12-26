# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Amplitude along rays in three dimensions, from the spreading of neighbouring rays.

The power radiated into a small solid angle stays between the rays around it. With the area :math:`A` of the wave front per solid angle of
launch, a transmitter of power :math:`P` and gain :math:`G` gives the power density and the peak electric field

.. math:: S = \frac{P G}{4\pi |A|}, \qquad |E| = \sqrt{2 Z_0 S / n}

In free space :math:`A` is the square of the distance. The gain is that in the direction of launch, over an isotropic source.
**Not included:** absorption (`skymamba.absorption.along_ray` gives it in decibels), waves reflected by the ground near the transmitter or
the receiver, and the magnetic field.

**Small fans, not variational equations.** Around every ray six more are launched, ``focusing.angle_step_rad`` away. Variational equations
would give the same derivatives without a difference, but they need the second derivatives of the density. A `skymamba.contracts.Medium`
does not give these, and differences of its gradient would bring the finite step back. The price is small: the tracer is accurate to
millimetres in smooth layers and to 0.3 m behind a kink in the density, where the fan is hundreds of metres wide. The area is then right to
1e-5 of itself in a Chapman layer and to 5e-5 in a quasi-parabolic one.

**The step fits the ray.** Close to penetration the landing point runs away as the logarithm of the angle that is left, and neighbours at
the usual step say nothing about the ray. So four more rays, twice as far away, measure the area again. The error of a central
difference goes as the square of the step, and the difference of the two areas gives it. Where it is above ``focusing.max_area_error``
anywhere on a ray, that ray gets a new fan of seven, two to ten times closer, until two fans agree. Points that were right keep their
values. Where no fans agree down to ``focusing.min_angle_step_rad``, or the neighbours end in another way than the ray, the area is NaN,
with an `AccuracyWarning`. In a Chapman layer the area is right to 5e-4 from 1 to 0.0001 degrees below penetration.

**Cost.** Twelve rays are traced for each one, and seven more for every closer fan. Fans of ordinary rays take 1.3 to 2 times as long as
one fixed step would. A ray 0.3 to 0.01 degrees below penetration needs one or two closer fans and takes 2 to 3 times as long as another;
thin layers and rough media need them more often.

**Caustics.** Where neighbouring rays cross, the area is zero and geometric optics gives an infinite field; the skip distance is such a
place. The true field is finite there, and is not computed here. Close to a caustic two rays merge, and the phase between them,

.. math:: \Delta\phi = \tfrac{2}{3}\, k\, |p'|\, |D'|^3 / D''^2

(:math:`D` is the distance across the ray and :math:`p` the direction there, as functions of the angle of launch), tells how far away it
is. (This is of lowest order: up to 1.5 times too large or too small at 2 rad in a Chapman layer.) Where it is below
``focusing.min_caustic_phase_rad`` the amplitude is NaN and `FocusedRay.near_caustic` is true. If the end of a ray is such a place, an
`AccuracyWarning` is given. The same test finds high rays so close to penetration that rays do not describe the wave. Beyond a caustic the
amplitude is right again, and the phase of the wave is ahead by a quarter of a turn; `FocusedRay.caustics` counts them. A focus in both
directions at one point would count twice and is not noticed: this happens at the antipode, and
in media that are the same all round a vertical ray.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S, C_M_S, MU0_H_M
from ..contracts import ComplexArray, FloatArray, Medium, RayPath
from ..errors import AccuracyWarning, ConfigError, InputError
from ..parameters import ParameterSet, default_parameters
from . import _geometry as geo
from .ray3d import Fan, Settings, Source, launch, launch_angles, trace

IntArray = npt.NDArray[np.int64]
Z0_OHM = MU0_H_M * C_M_S
_FAN = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]], dtype=float)
"""Steps in elevation and across, of a ray and its neighbours."""
_WIDER = 2.0
_CROSS = np.arange(1, 5)  # the neighbours that give the area
_TWO_FANS = np.concatenate([_FAN, _WIDER * _FAN[_CROSS]])
_R, _P = slice(0, 3), slice(3, 6)
_LEVEL = 1.0e-9  # refractive index below which a ray has no direction
_WIDEST = 0.01  # largest angle to a neighbour, rad
_CLOSER = (0.1, 0.5)  # bounds of the ratio of a step to the one before


@dataclass(frozen=True)
class FocusedRay:
    """A ray with the amplitude of its wave at each of its ``n`` points."""

    ray: RayPath
    area_km2_sr: FloatArray
    """Area of the wave front per solid angle of launch; its sign changes at each caustic. NaN where fans do not give it."""
    index: FloatArray
    """Refractive index."""
    caustics: IntArray
    """Number of caustics passed."""
    caustic_phase_rad: FloatArray
    """Phase between the two rays that merge at the nearest caustic: large far away from it."""
    near_caustic: npt.NDArray[np.bool_]
    """The amplitude cannot be had from rays here, because of a caustic."""
    e_v_m: FloatArray
    """Peak electric field without absorption, V/m; NaN at the source, near a caustic, and where the area is not known."""

    @property
    def phase_rad(self) -> FloatArray:
        """Phase of the field over that at the source, for ``exp(+i omega t)``: it falls along the ray, and rises by pi/2 at a caustic."""
        k = 2.0 * np.pi * self.ray.freq_hz / C_KM_S
        return np.asarray(0.5 * np.pi * self.caustics - k * self.ray.phase_path_km)

    @property
    def field_v_m(self) -> ComplexArray:
        """Complex field, amplitude and phase together."""
        return np.asarray(self.e_v_m * np.exp(1j * self.phase_rad), dtype=np.complex128)


def free_space_field_v_m(distance_km: npt.ArrayLike, *, power_w: float = 1.0, gain: npt.ArrayLike = 1.0) -> FloatArray:
    """Peak electric field of a transmitter in free space, V/m."""
    strength = 2.0 * Z0_OHM * power_w * np.asarray(gain, dtype=float) / (4.0 * np.pi)
    return np.asarray(np.sqrt(strength) / (1.0e3 * np.asarray(distance_km, dtype=float)))


class _Bundles:
    """Smooth curves through the points of every ray of a fan: position, momentum and its rate of change at any group path."""

    def __init__(self, fan: Fan, together: int) -> None:
        ray = np.concatenate([p[0] for p in fan.points])
        tau = np.concatenate([p[1] for p in fan.points])
        order = np.lexsort((tau, ray))
        y = np.concatenate([p[2] for p in fan.points])[order]
        self.tau, self.r, self.p = tau[order], y[:, _R], y[:, _P]
        self.turn = np.nan_to_num(fan.rhs(y)[:, _P])  # a ray may end on the edge of the medium
        self.end = np.cumsum(np.bincount(ray, minlength=len(fan.ends.code))) - 1
        self.long = 1.0 + 2.0 * float(np.max(self.tau))
        self.key = ray[order] * self.long + self.tau
        kind = fan.ends.code.reshape(-1, together)  # a ray and its neighbours
        self.stray = (kind != kind[:, :1]).ravel()
        """Rays that ended in another way than the middle one of their fan."""

    def at(self, ray: IntArray, tau: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Values from the quintic through both ends of a step; NaN beyond the end of a ray that strayed."""
        last = self.end[ray]
        i = np.minimum(np.searchsorted(self.key, ray * self.long + tau, side="right") - 1, last - 1)
        j, h = i + 1, (self.tau[i + 1] - self.tau[i])[:, None]
        safe = np.where(h > 0, h, 1.0)
        s = np.clip((tau - self.tau[i])[:, None] / safe, 0.0, 1.0)
        # what is left after the parabola of the first end, as s^3 (c3 + c4 s + c5 s^2)
        d0 = self.r[j] - self.r[i] - h * self.p[i] - 0.5 * h * h * self.turn[i]
        d1 = h * (self.p[j] - self.p[i] - h * self.turn[i])
        d2 = h * h * (self.turn[j] - self.turn[i])
        c3, c4, c5 = 10 * d0 - 4 * d1 + 0.5 * d2, -15 * d0 + 7 * d1 - d2, 6 * d0 - 3 * d1 + 0.5 * d2
        t = s * h
        r = self.r[i] + t * self.p[i] + 0.5 * t * t * self.turn[i] + s**3 * (c3 + s * (c4 + s * c5))
        p = self.p[i] + t * self.turn[i] + s**2 * (3 * c3 + s * (4 * c4 + s * 5 * c5)) / safe
        turn = self.turn[i] + s * (6 * c3 + s * (12 * c4 + s * 20 * c5)) / safe**2
        # a little beyond the end, where the middle ray lands later: on with the last curvature
        over = (tau - self.tau[last])[:, None]
        past = over > 0
        lost = past & self.stray[ray][:, None]
        r = np.where(past, self.r[last] + over * self.p[last] + 0.5 * over**2 * self.turn[last], r)
        p = np.where(past, self.p[last] + over * self.turn[last], p)
        turn = np.where(past, self.turn[last], turn)
        return np.where(lost, np.nan, r), np.where(lost, np.nan, p), np.where(lost, np.nan, turn)


def _neighbours(direction: FloatArray, step: FloatArray, offsets: FloatArray) -> FloatArray:
    """Directions ``(k n, 3)`` of fans of k rays around n unit vectors (east, north, up), each with its own step."""
    e, n, u = direction.T
    level = np.hypot(e, n)
    flat = np.where(level > 0, level, 1.0)
    ahead = np.stack([np.where(level > 0, e / flat, 0.0), np.where(level > 0, n / flat, 1.0)], axis=-1)
    rise = np.column_stack([-u[:, None] * ahead, level])
    side = np.cross(direction, rise)  # rise x side is the direction of the ray
    d = direction[:, None] + step[:, None, None] * (offsets[None, :, :1] * rise[:, None] + offsets[None, :, 1:] * side[:, None])
    return np.asarray((d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3))


def _area(cross: FloatArray, middle: FloatArray, step: FloatArray) -> FloatArray:
    """Area per solid angle, from the positions ``(4, m, 3)`` of the neighbours in elevation and across, and the momentum of the ray."""
    size = np.maximum(np.linalg.norm(middle, axis=-1), _LEVEL)
    wide = np.cross(cross[0] - cross[1], cross[2] - cross[3])
    return np.asarray(np.einsum("mi,mi->m", wide, middle) / (size * (2 * step) ** 2))


def _caustic_phase(r: FloatArray, p: FloatArray, turn: FloatArray, step: FloatArray, k: float) -> FloatArray:
    """Phase between the rays that merge at the nearest caustic.

    From position, momentum and its rate of change of the seven rays, ``(7, m, 3)``, at the same group path.
    """
    step = step[:, None]
    size = np.maximum(np.linalg.norm(p[0], axis=-1), _LEVEL)
    along = p[0] / size[:, None]
    first = np.stack([r[1] - r[2], r[3] - r[4]]) / (2 * step)
    slope = np.stack([p[1] - p[2], p[3] - p[4]]) / (2 * step)
    second = np.stack([r[1] + r[2] - 2 * r[0], r[3] + r[4] - 2 * r[0]]) / step**2
    mixed = (r[5] + r[6] - r[1] - r[2] - r[3] - r[4] + 2 * r[0]) / (2 * step**2)
    # the change of group path that brings a neighbour into the plane across the middle ray
    late = -np.einsum("ami,mi->am", first, along) / size
    flat = first + late[..., None] * p[0]
    values, vectors = np.linalg.eigh(np.nan_to_num(np.einsum("ami,bmi->mab", flat, flat)))
    phase = np.full(size.shape, np.inf)
    # v: angle of launch, u: direction across the ray, in which the rays are closest to each other; then the direction across that
    for one, other in ((0, 1), (1, 0)):
        v, width = vectors[:, :, one].T, np.sqrt(np.maximum(values[:, one], 0.0))
        u = np.cross(along, np.einsum("am,ami->mi", vectors[:, :, other].T, flat))
        u /= np.maximum(np.linalg.norm(u, axis=-1), np.finfo(float).tiny)[:, None]
        when, turned = np.einsum("am,am->m", v, late)[:, None], np.einsum("am,ami->mi", v, slope)
        bend = (v[0] ** 2)[:, None] * second[0] + (v[1] ** 2)[:, None] * second[1] + 2 * (v[0] * v[1])[:, None] * mixed
        p1 = np.einsum("mi,mi->m", u, turned + when * turn[0])
        d2 = np.einsum("mi,mi->m", u, bend + 2 * when * turned + when**2 * turn[0])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            phase = np.fmin(phase, 2.0 / 3.0 * k * np.abs(p1) * width**3 / d2**2)
    return phase


@dataclass
class _Spread:
    """Spreading of the neighbours, at every point of some rays."""

    area: FloatArray
    phase: FloatArray
    index: FloatArray
    error: FloatArray
    """Estimated error of the area over the area; infinite where there is nothing to compare."""

    def open(self, allowed: float, least: float) -> npt.NDArray[np.bool_]:
        """Points whose area is not known well enough, and that are not certainly near a caustic.

        There the area is zero and its relative error has no meaning; but the phase goes as the cube of the area.
        """
        with np.errstate(invalid="ignore", over="ignore"):
            surely_near = self.phase * (1.0 + self.error) ** 3 < least
        return np.asarray(~(self.error <= allowed) & ~surely_near)

    def improve(self, here: npt.NDArray[np.bool_], other: _Spread, allowed: float) -> None:
        """Take the points ``here`` from closer fans, but for those that were known well enough: closer is noisier, behind a kink.

        Two wide fans can agree by chance on a wrong area, so the closer one must agree as well.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            change = np.abs(self.area[here] - other.area) / np.abs(other.area)
        bad = ~((self.error[here] <= allowed) & ((change <= allowed) | (other.area == 0)))
        where = np.flatnonzero(here)[bad]
        for mine, new in (
            (self.area, other.area),
            (self.phase, other.phase),
            (self.index, other.index),
            (self.error, other.error),
        ):
            mine[where] = new[bad]


def _error(area: FloatArray, before: FloatArray, ratio: FloatArray) -> FloatArray:
    """Relative error of an area from the one of a fan ``ratio`` times as wide: that of a central difference goes as the step squared."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.nan_to_num(np.abs(area - before) / ((ratio**2 - 1) * np.abs(area)), nan=np.inf))


@dataclass(frozen=True)
class _Neighbourhood:
    """The rays, and what is needed to trace others beside them."""

    medium: Medium
    source: Source
    cfg: Settings
    stop_alt_km: float | None
    direction: FloatArray
    rays: list[RayPath]

    def fans(self, some: IntArray, step: FloatArray, offsets: FloatArray) -> list[FloatArray]:
        """Position, momentum and its rate of change, each ``(k, m, 3)``, of fans at the m points of the rays ``some``."""
        around = _neighbours(self.direction[some], step, offsets)
        fan = launch(self.medium, self.source, around, self.cfg, stop_alt_km=self.stop_alt_km, keep=True)
        bundles, k = _Bundles(fan, len(offsets)), len(offsets)
        count = np.array([self.rays[i].group_path_km.size for i in some])
        which, tau = np.repeat(np.arange(some.size), count), np.concatenate([self.rays[i].group_path_km for i in some])
        out = [np.stack(v) for v in zip(*(bundles.at(k * which + j, tau) for j in range(k)), strict=True)]
        # a neighbour that ended in another way can be a little further on, and says nothing about the spreading
        ray, neighbour = np.nonzero(bundles.stray.reshape(-1, k))
        for v in out:
            v[neighbour, np.cumsum(count)[ray] - 1] = np.nan
        return out

    def spread(self, some: IntArray, step: FloatArray, before: FloatArray | None, ratio: FloatArray) -> _Spread:
        """Spreading at the points of the rays ``some``, compared with the area ``before`` of wider fans, or else with four rays more."""
        count = np.array([self.rays[i].group_path_km.size for i in some])
        at = np.repeat(step, count)
        r, p, turn = self.fans(some, step, _TWO_FANS if before is None else _FAN)
        n, k = len(_FAN), 2.0 * np.pi * self.source.freq_hz / C_KM_S
        area = _area(r[_CROSS], p[0], at)
        if before is None:
            before = _area(r[n:], p[0], _WIDER * at)
        phase = np.where(np.isfinite(area), _caustic_phase(r[:n], p[:n], turn[:n], at, k), np.nan)
        out = _Spread(area, phase, np.linalg.norm(p[0], axis=-1), _error(area, before, np.repeat(ratio, count)))
        out.error[np.cumsum(count) - count] = 0.0  # the source itself
        return out


def _settle(beside: _Neighbourhood, step: FloatArray, least_step: float, allowed: float, least_phase: float) -> _Spread:
    """Spreading along all rays, from fans that are made closer where the area still depends on the step."""
    count, step = np.array([ray.group_path_km.size for ray in beside.rays]), step.copy()
    owner = np.repeat(np.arange(count.size), count)
    out = beside.spread(np.arange(count.size), step, None, np.full(count.size, _WIDER))
    while True:
        unsettled = out.open(allowed, least_phase)
        worst = np.zeros(count.size)
        np.maximum.at(worst, owner[unsettled], out.error[unsettled])
        todo = np.flatnonzero((worst > 0) & (step > least_step))
        if not todo.size:
            break
        closer = np.maximum(step[todo] * np.clip(0.5 * np.sqrt(allowed / worst[todo]), *_CLOSER), least_step)
        here = np.isin(owner, todo)
        out.improve(here, beside.spread(todo, closer, out.area[here], step[todo] / closer), allowed)
        step[todo] = closer
    out.area[unsettled] = np.nan
    return out


def _count(area: FloatArray) -> IntArray:
    """Number of changes of sign up to each point."""
    known = np.flatnonzero(np.isfinite(area) & (area != 0))
    out = np.zeros(area.size, dtype=np.int64)
    out[known[1:]] = np.diff(np.sign(area[known])) != 0
    return np.cumsum(out)


def _gains(gain: npt.ArrayLike, elevation_deg: npt.ArrayLike, azimuth_deg: npt.ArrayLike) -> FloatArray:
    try:
        g = np.broadcast_to(np.asarray(gain, dtype=float), np.broadcast(elevation_deg, azimuth_deg).shape).ravel()
    except ValueError as e:
        raise InputError(f"gain does not broadcast with the angles: {e}") from e
    if not (np.isfinite(g).all() and (g >= 0).all()):
        raise InputError("gain must be finite and not negative")
    return g


def trace_focused(
    medium: Medium,
    freq_hz: float,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    power_w: float = 1.0,
    gain: npt.ArrayLike = 1.0,
    params: ParameterSet | None = None,
    **options: Any,
) -> list[FocusedRay]:
    """Trace rays and find the amplitude of the wave along each of them.

    Parameters
    ----------
    medium, freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg, params
        As in `skymamba.raytrace.ray3d.trace`; also the settings ``focusing.*``.
    power_w : float
        Power radiated.
    gain : array_like
        Power gain towards each ray over an isotropic source; broadcasts with the angles.
    **options
        ``tx_alt_km``, ``time_s``, ``max_path_km``, ``step_km``, ``tol`` and ``stop_alt_km`` of `skymamba.raytrace.ray3d.trace`.

    Returns
    -------
    list of FocusedRay
        In the order of `skymamba.raytrace.ray3d.trace`.

    Warns
    -----
    AccuracyWarning
        When a ray ends near a caustic; or when its neighbours, however close, end in another way (for example they penetrate) or do not
        agree on the area somewhere along it. There is no amplitude there.

    Notes
    -----
    Two caustics within one step of a ray (``ray3d.max_step_km``) are not noticed. The magnetic field is left out: there is no
    amplitude for O and X rays (`skymamba.raytrace.magnetoionic`).
    """
    q = default_parameters() if params is None else params
    step, least = q.number("focusing.angle_step_rad"), q.number("focusing.min_caustic_phase_rad")
    if not 0 < step < _WIDEST:
        raise ConfigError(f"focusing.angle_step_rad must be between 0 and {_WIDEST}, got {step}")
    least_step, allowed = q.number("focusing.min_angle_step_rad"), q.number("focusing.max_area_error")
    if not (least_step > 0 and 0 < allowed < 1):
        raise ConfigError(
            "focusing.min_angle_step_rad must be positive and focusing.max_area_error between 0 and 1, "
            f"got {least_step} and {allowed}"
        )
    if not (np.isfinite(power_w) and power_w > 0):
        raise InputError(f"power_w must be positive, got {power_w}")
    rays = trace(
        medium, freq_hz, elevation_deg, azimuth_deg, tx_lat_deg=tx_lat_deg, tx_lon_deg=tx_lon_deg, params=params, **options
    )
    if not rays:
        return []
    tx_alt = float(options.get("tx_alt_km", 0.0))
    direction = geo.direction_enu(*launch_angles(elevation_deg, azimuth_deg, tx_alt))
    lowest = _neighbours(direction, np.full(len(rays), step), _FAN)[:, 2].reshape(len(rays), -1).min(axis=1)
    if tx_alt == 0 and (lowest <= 0).any():
        raise InputError(
            f"a ray within {step} rad (focusing.angle_step_rad) of the horizon has neighbours that go into the ground"
        )
    cfg = Settings.read(
        params, max_path_km=options.get("max_path_km"), max_step_km=options.get("step_km"), tol_km=options.get("tol")
    )
    source = Source(float(freq_hz), float(tx_lat_deg), float(tx_lon_deg), tx_alt, float(options.get("time_s", 0.0)))
    beside = _Neighbourhood(medium, source, cfg, options.get("stop_alt_km"), direction, rays)
    # the wider fan of a low ray must stay above the ground too
    low = (tx_alt == 0) & (_neighbours(direction, np.full(len(rays), _WIDER * step), _FAN)[:, 2].reshape(len(rays), -1) <= 0)
    spread = _settle(beside, np.where(low.any(axis=1), step / _WIDER, step), least_step, allowed, least)

    count = np.array([r.group_path_km.size for r in rays])
    strength = 2.0 * Z0_OHM * power_w * np.repeat(_gains(gain, elevation_deg, azimuth_deg), count) / (4.0 * np.pi)
    cuts = np.cumsum(count)[:-1]
    parts = (np.split(v, cuts) for v in (spread.area, spread.index, spread.phase, strength))
    out = [_focused(ray, a, n, d, s, least) for ray, a, n, d, s in zip(rays, *parts, strict=True)]
    _warn(out, least)
    return out


def _focused(
    ray: RayPath, area: FloatArray, index: FloatArray, phase: FloatArray, strength: FloatArray, least: float
) -> FocusedRay:
    area[0] = 0.0
    near = phase < least
    near[0] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.sqrt(strength / (index * np.abs(area))) / 1.0e3
    e[near | (area == 0) | (index < _LEVEL)] = np.nan
    return FocusedRay(ray, area, index, _count(area), phase, near, e)


def _warn(rays: list[FocusedRay], least: float) -> None:
    near = sum(bool(r.near_caustic[-1]) for r in rays)
    lost = sum(bool(np.isnan(r.area_km2_sr).any()) for r in rays)
    if near:
        warnings.warn(
            f"{near} of {len(rays)} rays end near a caustic, less than {least:g} rad from it (focusing.min_caustic_phase_rad), for "
            "example a skip distance: rays give no amplitude there",
            AccuracyWarning,
            stacklevel=3,
        )
    if lost:
        warnings.warn(
            f"{lost} of {len(rays)} rays have neighbours that end in another way or do not agree on the spreading, however close: no "
            "amplitude is given there",
            AccuracyWarning,
            stacklevel=3,
        )


__all__ = ["FocusedRay", "free_space_field_v_m", "trace_focused"]
