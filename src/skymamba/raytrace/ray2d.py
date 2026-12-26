# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Rays in the great-circle plane through the transmitter, without the magnetic field.

The equations are Hamilton's for ``H = (p^2 - n^2) / 2``, with ``n^2 = 1 - X`` and ``X = (fp/f)^2`` (Haselgrove 1955; Budden 1985, The
Propagation of Radio Waves, chapter 14), in polar coordinates: distance ``r`` from the centre of the Earth and angle ``phi`` along the
great circle. The variable is the group path ``tau``:

.. math::
    \frac{dr}{d\tau} = p_r, \quad \frac{d\varphi}{d\tau} = \frac{L}{r^2}, \quad
    \frac{dp_r}{d\tau} = \frac{L^2}{r^3} - \frac12 \frac{\partial X}{\partial r}, \quad
    \frac{dL}{d\tau} = -\frac12 \frac{\partial X}{\partial\varphi}

``L = r n cos(elevation)`` is Bouguer's invariant: it changes only through a horizontal gradient. Nothing is divided by ``n``, so a turning
point needs no special care, at vertical incidence too. Phase path (``n^2``) and geometric length (``|p|``) are integrated with the ray.

**What a plane neglects.** The density gradient across the plane is ignored, so there is no sideways deflection: no change of azimuth and
no landing point beside the great circle. How far the ray would have been pushed is estimated along the way, to first order: with ``q`` the
small angle to the right of the plane, ``dq/dtau = m/r^2`` and ``dm/dtau = -(L/r)^2 q - r (dX/dc)/2``, where ``dX/dc`` is the gradient of X
across the plane per km. The second derivative of the density across the plane is left out. Every ray reports the result at its end,
``meta["sideways_km"]`` (positive to the right), and the largest gradient, ``meta["cross_gradient_per_km"]``. An `AccuracyWarning` is given
if a ray is pushed by more than ``ray2d.max_sideways_km``: use the tracer in three dimensions then. The magnetic field (O and X modes) and
the change of the medium during the flight are ignored as well.

All rays advance together, each with its own step, by the 5(4) pair of Dormand and Prince (1980, J. Comput. Appl. Math. 6, 19).
Error control cannot notice a layer that no step has touched. A step therefore ends just inside the next layer that the medium declares
(`skymamba.contracts.ThinLayer`) and stays within a fraction of its scales there, in height and along the ground. Everywhere a step has
a largest length, ``ray2d.max_step_km``, and a largest change of height, ``ray2d.max_height_step_km``.

**Limit:** a medium that declares nothing is looked at only at these steps, and a layer or wall much thinner than them can then be
passed without a sign.

A jump in density has no gradient that could turn the ray. An `AccuracyWarning` is given if ``|p^2 - n^2|`` exceeds
``ray2d.max_dispersion_error``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, NamedTuple, TypeAlias
from warnings import warn

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, Mode, RayPath, RayStatus, thin_layers
from ..errors import AccuracyWarning, ConfigError, GridError, InputError
from ..parameters import ParameterSet, default_parameters
from ..units import plasma_frequency_hz
from ._steps import BoolArray, LayerSteps, Motion, dormand_prince, first_passage, step_factor, turning_height

IntArray = npt.NDArray[np.int64]

_NEAR_POLE = 1e-3  # cosine of the latitude
_NEGATIVE_X = -1e-6  # rounding of an interpolated density passes, a negative density does not

# rows of the state: height (km), angle along the great circle (rad), p_r, L / RE, phase path (km), geometric length (km); then what the
# plane neglects, without error control: angle q to the right (rad), its momentum m (km), and the integral of dX/dc, whose rate is wanted
_ALT, _PHI, _PR, _L, _PHASE, _LENGTH, _Q, _M, _CROSS = range(9)
_N_CONTROLLED = _Q


@dataclass(frozen=True)
class Settings:
    """Settings of the solver; ``defaults/raytrace2d.toml`` explains each."""

    max_step_km: float
    max_height_step_km: float
    thin_layer_fraction: float
    tol_km: float
    direction_scale_km: float
    min_step_km: float
    edge_tol_km: float
    landing_tol_km: float
    max_path_km: float
    max_steps: float
    max_sideways_km: float
    max_dispersion_error: float

    @classmethod
    def read(cls, params: ParameterSet | None, **arguments: float | None) -> Settings:
        """Take the values from ``params`` (None: the shipped ones); arguments that are not None win."""
        p = default_parameters() if params is None else params
        values = {}
        for name in (f.name for f in fields(cls)):
            given = arguments.get(name)
            values[name] = p.number(f"ray2d.{name}") if given is None else float(given)
            if not (np.isfinite(values[name]) and values[name] > 0):
                raise ConfigError(f"ray2d.{name} must be positive, got {values[name]}")
        return cls(**values)


@dataclass(frozen=True)
class Transmitter:
    """Where the rays start."""

    lat_deg: float
    lon_deg: float
    alt_km: float

    def __post_init__(self) -> None:
        if not np.all(np.isfinite([self.lat_deg, self.lon_deg, self.alt_km])):
            raise InputError("the position of the transmitter must be finite")
        if abs(self.lat_deg) > 90.0:  # noqa: PLR2004 - a latitude
            raise InputError(f"tx_lat_deg must be between -90 and 90, got {self.lat_deg}")
        if self.alt_km < 0:
            raise InputError(f"tx_alt_km must not be negative, got {self.alt_km}")


_Vector: TypeAlias = Sequence[float] | Sequence[FloatArray]


class _Place(NamedTuple):
    lat_deg: FloatArray
    lon_deg: FloatArray
    sin_az: FloatArray
    cos_az: FloatArray


class _GreatCircle:
    """The great circle through a point along an azimuth: one for all rays, or one for each (then every number is an array)."""

    def __init__(self, start: _Vector, ahead: _Vector, turn: float | FloatArray) -> None:
        self.start, self.ahead, self.turn = start, ahead, turn

    @classmethod
    def leaving(cls, tx: Transmitter, azimuth_deg: float) -> _GreatCircle:
        """Circle of all rays that leave one place in one direction."""
        lat, lon, az = np.radians([tx.lat_deg, tx.lon_deg, azimuth_deg])
        east = np.array([-np.sin(lon), np.cos(lon), 0.0])
        north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
        start = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        ahead = np.sin(az) * east + np.cos(az) * north
        return cls(start.tolist(), ahead.tolist(), float(np.cos(lat) * np.sin(az)))

    @classmethod
    def one_each(cls, circles: Sequence[_GreatCircle]) -> _GreatCircle:
        """Give each ray its own circle."""
        start, ahead = (list(np.array([getattr(c, name) for c in circles]).T) for name in ("start", "ahead"))
        return cls(start, ahead, np.array([c.turn for c in circles]))

    def only(self, which: BoolArray | IntArray) -> _GreatCircle:
        """The circles of some of the rays."""
        if not isinstance(self.turn, np.ndarray):
            return self
        return _GreatCircle(
            [np.asarray(v)[which] for v in self.start], [np.asarray(v)[which] for v in self.ahead], self.turn[which]
        )

    def at(self, phi: FloatArray) -> _Place:
        """Position and local heading at the angle ``phi`` from the start; the longitude is within -180 to 180.

        With ``level`` the cosine of the latitude, ``level sin(azimuth)`` is constant along a great circle (Clairaut) and
        ``level cos(azimuth)`` is the change of the height above the equator.
        """
        c, s = np.cos(phi), np.sin(phi)
        x, y, z = (c * a + s * b for a, b in zip(self.start, self.ahead, strict=True))
        climb = c * self.ahead[2] - s * self.start[2]
        level, lon = np.hypot(x, y), np.arctan2(y, x)
        near_pole = level < _NEAR_POLE
        divisor = np.where(near_pole, 1.0, level)
        sin_az, cos_az = self.turn / divisor, climb / divisor
        if near_pole.any():  # there the quotients lose their digits
            ahead = c * self.ahead[0] - s * self.start[0], c * self.ahead[1] - s * self.start[1]
            sin_az = np.where(near_pole, ahead[1] * np.cos(lon) - ahead[0] * np.sin(lon), sin_az)
            cos_az = np.where(near_pole, climb * level - z * (ahead[0] * np.cos(lon) + ahead[1] * np.sin(lon)), cos_az)
        return _Place(np.degrees(np.arctan2(z, level)), np.degrees(lon), sin_az, cos_az)


class _Equations:
    """Rates of change of the state, rows as listed above; NaN where the medium is not defined. Each ray has its own frequency."""

    def __init__(self, medium: Medium, freq_hz: FloatArray, circle: _GreatCircle, time_s: float) -> None:
        self.medium, self.circle, self.time_s = medium, circle, time_s
        self.freq_hz = freq_hz
        self.x_per_ne = float(plasma_frequency_hz(1.0)) ** 2 / freq_hz**2

    def only(self, which: BoolArray) -> _Equations:
        """The equations of some of the rays."""
        return _Equations(self.medium, self.freq_hz[which], self.circle.only(which), self.time_s)

    def field(self, alt_km: FloatArray, phi: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """X and its gradient upwards, along the plane and to the right of it, per km."""
        at = self.circle.at(phi)
        m = self.medium.state(at.lat_deg, at.lon_deg, alt_km, self.time_s)
        x, grad = self.x_per_ne * m.ne_m3, self.x_per_ne[:, None] * m.grad_ne_m3_km
        if np.any(x < _NEGATIVE_X):
            raise InputError(f"the medium gives a negative density, down to {np.nanmin(m.ne_m3):.3g} m^-3")
        # after a stage outside the medium the next one has no position (NaN), and the medium may answer anything there
        known = np.isfinite(grad)
        if not known.all() and np.any(np.isfinite(x) & np.isfinite(alt_km) & ~known.all(axis=-1)):
            raise InputError("the medium gives a density without its gradient (NaN)")
        east, north, up = grad[..., 0], grad[..., 1], grad[..., 2]
        return x, up, east * at.sin_az + north * at.cos_az, east * at.cos_az - north * at.sin_az

    def __call__(self, y: FloatArray) -> FloatArray:
        """Derivative of the state with respect to the group path."""
        x, up, along, across = self.field(y[_ALT], y[_PHI])
        r = RE_KM + y[_ALT]
        level = y[_L] * RE_KM / r  # n cos(elevation)
        length = np.hypot(y[_PR], level)
        ray = [y[_PR], level / r, level**2 / r - 0.5 * up, -0.5 * r / RE_KM * along, 1.0 - x, length]
        return np.stack([*ray, y[_M] / r**2, -(level**2) * y[_Q] - 0.5 * r * across, across])


def _motion(y: FloatArray) -> Motion:
    """Height and its rate of change with the group path."""
    return y[_ALT], y[_PR]


def _shorten(
    rhs: _Equations, y: FloatArray, k1: FloatArray, h: FloatArray, above: BoolArray, level_km: float, tol: float
) -> tuple[FloatArray, FloatArray]:
    """Shorten steps until each ends on the level: Newton on the length of the step, kept inside a bracket.

    ``above`` is the side at the start. A ray that has arrived keeps its step while others go on.
    """
    lo, hi, h = np.zeros_like(h), h.copy(), h.copy()
    new = y
    for _ in range(60):  # bisection alone gets from 5 km to 1e-17 km
        new = dormand_prince(rhs, y, k1, h)[0]
        miss = new[_ALT] - level_km
        there = np.abs(miss) <= tol
        if there.all():
            break
        same = (miss >= 0) == above
        lo, hi = np.where(same, h, lo), np.where(same, hi, h)
        newton = h - miss / np.where(new[_PR] == 0, np.inf, new[_PR])
        h = np.where(there, h, np.where((newton > lo) & (newton < hi), newton, 0.5 * (lo + hi)))
    return new, h


class _Fan:
    """The rays of one call, from launch to end. ``y``, ``tau``, ``k1``, ``h``, ``may_grow`` and ``ray`` hold the rays still under way."""

    def __init__(self, rhs: _Equations, y0: FloatArray, cfg: Settings, stop: _Stop) -> None:
        n, stop_alt_km = y0.shape[1], stop.alt_km
        self.farthest_rad = np.inf if stop.ground_km is None else stop.ground_km / RE_KM
        self.rhs, self.cfg = rhs, cfg
        self.layers = LayerSteps(thin_layers(rhs.medium), cfg.thin_layer_fraction, cfg.max_height_step_km)
        self.levels = [] if stop_alt_km is None else [(stop_alt_km, RayStatus.TARGET_HEIGHT)]
        self.levels.append((0.0, RayStatus.GROUND))
        self.status = [RayStatus.FAILED] * n
        self.cross = np.zeros(n)
        self.mismatch = np.zeros(n)
        self.apex_km = y0[_ALT].copy()
        self.points: list[tuple[IntArray, FloatArray, FloatArray]] = []
        self.ray, self.y, self.tau = np.arange(n), y0, np.zeros(n)
        self.k1, self.h = rhs(y0), np.full(n, cfg.max_step_km)
        self.may_grow = np.ones(n, dtype=bool)
        self._record(np.ones(n, dtype=bool))

    def run(self) -> None:
        """Advance every ray to its end."""
        for _ in range(int(self.cfg.max_steps)):
            if not self.ray.size:
                break
            self._advance()

    def _advance(self) -> None:
        cfg = self.cfg
        start = _motion(self.y)
        level = np.abs(self.y[_L]) * RE_KM / (RE_KM + self.y[_ALT])  # negative once a ray has been turned back
        longest = np.minimum(cfg.max_step_km, self.layers.longest(start, self.k1[_PR], level, self._place))
        h = np.minimum(np.minimum(self.h, longest), cfg.max_path_km - self.tau)
        with np.errstate(invalid="ignore"):
            new, k7, err = dormand_prince(self.rhs, self.y, self.k1, h)
        err[[_PHI, _PR, _L]] *= np.array([[RE_KM], [cfg.direction_scale_km], [cfg.direction_scale_km]])
        size = np.abs(err[:_N_CONTROLLED]).max(axis=0) / cfg.tol_km
        outside = ~(np.isfinite(size) & np.isfinite(k7).all(axis=0))
        good = ~outside & ((size <= 1.0) | (h <= cfg.min_step_km))
        factor = step_factor(np.where(outside, np.nan, size))
        factor = np.where(self.may_grow | ~good, factor, np.minimum(factor, 1.0))  # not right after a step that failed
        self.h, self.may_grow = np.maximum(h * factor, cfg.min_step_km), good

        passed = self._pass_levels(good, new, h)
        go = good & ~passed
        self._note_apex(go, new, h)
        self.y, self.k1 = np.where(go, new, self.y), np.where(go, k7, self.k1)
        self.tau = np.where(go, self.tau + h, self.tau)
        self._record(go)
        spent = go & ((cfg.max_path_km - self.tau <= cfg.min_step_km) | (np.abs(self.y[_PHI]) >= self.farthest_rad))
        edge = outside & (h <= cfg.edge_tol_km)
        self._end(spent, RayStatus.MAX_LENGTH)
        self._end_at_edge(edge)
        self._keep(~(passed | spent | edge))

    def _place(self) -> tuple[FloatArray, FloatArray, float]:
        at = self.rhs.circle.at(self.y[_PHI])
        return at.lat_deg, at.lon_deg, self.rhs.time_s

    def _pass_levels(self, good: BoolArray, new: FloatArray, h: FloatArray) -> BoolArray:
        """End the rays that pass the target height or the ground in this step."""
        passed = np.zeros(good.shape, dtype=bool)
        for level, status in self.levels:
            above = (self.y[_ALT] >= level) | (level == 0)  # a ray that starts on the ground is above it, whatever the rounding
            within = first_passage(_motion(self.y), _motion(new), h, above, level)
            here = good & ~passed & np.isfinite(within)
            if here.any():
                y, k1 = self.y[:, here], self.k1[:, here]
                last, used = _shorten(self.rhs.only(here), y, k1, within[here], above[here], level, self.cfg.landing_tol_km)
                self._note_apex(here, last, used)
                self.points.append((self.ray[here], self.tau[here] + used, last))
                self._end(here, status)
                passed |= here
        return passed

    def _note_apex(self, which: BoolArray, new: FloatArray, h: FloatArray) -> None:
        """Raise the greatest height of rays by what they reach in a step; ``new`` and ``h`` hold all rays under way or only these."""
        if new.shape[1] != np.count_nonzero(which):
            new, h = new[:, which], h[which]
        ray, start, end = self.ray[which], _motion(self.y[:, which]), _motion(new)
        self.apex_km[ray] = np.fmax(self.apex_km[ray], np.fmax(end[0], turning_height(start, end, h)[1]))

    def _record(self, which: BoolArray) -> None:
        ray, rate = self.ray[which], self.k1[:, which]
        self.points.append((ray, self.tau[which], self.y[:, which]))
        self.cross[ray] = np.maximum(self.cross[ray], np.abs(rate[_CROSS]))
        self.mismatch[ray] = np.maximum(self.mismatch[ray], np.abs(rate[_PHASE] - rate[_LENGTH] ** 2))

    def _end(self, which: BoolArray, status: RayStatus) -> None:
        for ray in self.ray[which]:
            self.status[ray] = status

    def _end_at_edge(self, edge: BoolArray) -> None:
        """A ray penetrates if it climbs and the medium also ends straight above it; otherwise it left through a side."""
        if edge.any():
            alt, phi = self.y[_ALT] + 2.0 * self.cfg.edge_tol_km, self.y[_PHI]
            top = (self.y[_PR] > 0) & ~np.isfinite(self.rhs.field(alt, phi)[0])
            self._end(edge & top, RayStatus.PENETRATED)
            self._end(edge & ~top, RayStatus.LEFT_GRID)

    def _keep(self, which: BoolArray) -> None:
        if not which.all():
            self.rhs = self.rhs.only(which)
            self.ray, self.tau = self.ray[which], self.tau[which]
            self.h, self.may_grow = self.h[which], self.may_grow[which]
            self.y, self.k1 = self.y[:, which], self.k1[:, which]


class _Stop(NamedTuple):
    """Where rays end before they land; None: nowhere."""

    alt_km: float | None = None
    ground_km: float | None = None


class _Launch(NamedTuple):
    """One entry for each ray."""

    freq_hz: FloatArray
    elevation_deg: FloatArray
    azimuth_deg: Sequence[float]
    start: Sequence[Transmitter]


def _launch_state(rhs: _Equations, start: Sequence[Transmitter], elevation_deg: FloatArray) -> FloatArray:
    alt = np.array([tx.alt_km for tx in start])
    x0 = rhs.field(alt, np.zeros(elevation_deg.size))[0]
    if not np.isfinite(x0).all():
        tx = start[int(np.argmin(np.isfinite(x0)))]
        place = f"({tx.lat_deg}, {tx.lon_deg}, {tx.alt_km} km) at time_s = {rhs.time_s:g}"
        raise GridError(f"the transmitter {place} is outside the medium")
    if (x0 >= 1.0).any():
        raise InputError(f"no wave leaves the transmitter: the plasma frequency there is above {float(np.min(rhs.freq_hz)):g} Hz")
    y = np.zeros((9, elevation_deg.size))
    n0, el = np.sqrt(1.0 - x0), np.radians(elevation_deg)
    y[_ALT], y[_PR], y[_L] = alt, n0 * np.sin(el), n0 * np.cos(el) * (1.0 + alt / RE_KM)
    return y


def _paths(fan: _Fan, launch: _Launch, circle: _GreatCircle, meta: dict[str, Any]) -> list[RayPath]:
    """Sort the points by ray and turn them into `RayPath`."""
    ray = np.concatenate([p[0] for p in fan.points])
    order = np.argsort(ray, kind="stable")
    tau = np.concatenate([p[1] for p in fan.points])[order]
    y = np.concatenate([p[2] for p in fan.points], axis=1)[:, order]
    fan.points.clear()  # they are as large as the result
    at = circle.only(ray[order]).at(y[_PHI])
    level = y[_L] * RE_KM / (RE_KM + y[_ALT])
    direction = np.stack([level * at.sin_az, level * at.cos_az, y[_PR]], axis=-1)
    n = np.hypot(level, y[_PR])[:, None]
    direction = np.where(n > 0, direction / np.where(n > 0, n, 1.0), [0.0, 0.0, 1.0])
    cuts = np.cumsum(np.bincount(ray, minlength=launch.elevation_deg.size))[:-1]
    out = []
    for i, k in enumerate(np.split(np.arange(ray.size), cuts)):
        tx = launch.start[i]
        own: dict[str, Any] = {
            "tx_lat_deg": tx.lat_deg,
            "tx_lon_deg": tx.lon_deg,
            "tx_alt_km": tx.alt_km,
            "azimuth_deg": launch.azimuth_deg[i],
            "elevation_deg": float(launch.elevation_deg[i]),
            "apex_km": float(fan.apex_km[i]),
            "cross_gradient_per_km": float(fan.cross[i]),
            "sideways_km": float(RE_KM * y[_Q, k[-1]]),
            "dispersion_error": float(fan.mismatch[i]),
        }
        if fan.status[i] is RayStatus.FAILED:
            own["reason"] = f"not finished after {int(fan.cfg.max_steps)} steps"
        line = (at.lat_deg[k], at.lon_deg[k], y[_ALT, k], direction[k], y[_LENGTH, k], tau[k], y[_PHASE, k])
        out.append(RayPath(float(launch.freq_hz[i]), Mode.ISOTROPIC, fan.status[i], *line, meta | own))
    return out


def _warn_across(rays: list[RayPath], limit_km: float) -> None:
    worst = max((abs(r.meta["sideways_km"]) for r in rays), default=0.0)
    if worst > limit_km:
        text = f"the neglected gradient across the plane pushes a ray about {worst:.2g} km sideways (ray2d.max_sideways_km = {limit_km:g})"
        warn(f"{text}: trace in three dimensions", AccuracyWarning, stacklevel=3)


def _warn_dispersion(rays: list[RayPath], limit: float) -> None:
    errors = np.array([r.meta["dispersion_error"] for r in rays])
    bad = errors > limit
    if bad.any():
        text = (
            f"{bad.sum()} of {bad.size} rays met a density that does not follow from its gradient (a jump, or a wrong gradient)"
        )
        worst = f"|p^2 - n^2| reaches {errors.max():.2g}, ray2d.max_dispersion_error is {limit:g}"
        warn(f"{text}: {worst}", AccuracyWarning, stacklevel=3)


def _launches(freq_hz: npt.ArrayLike, elevation_deg: npt.ArrayLike, azimuth_deg: float) -> tuple[FloatArray, FloatArray]:
    """Check frequencies and elevations and broadcast them to two flat arrays."""
    try:
        f, el = np.broadcast_arrays(np.asarray(freq_hz, dtype=float), np.asarray(elevation_deg, dtype=float))
    except ValueError as e:
        raise InputError(f"freq_hz and elevation_deg do not broadcast: {e}") from e
    if not np.all(np.isfinite(f) & (f > 0)):
        raise InputError(f"freq_hz must be positive, got {freq_hz!r}")
    if not np.all((el > 0) & (el <= 90.0)):  # noqa: PLR2004 - the zenith
        raise InputError("elevation_deg must be above 0 and at most 90")
    if np.ndim(azimuth_deg) != 0 or not np.isfinite(azimuth_deg):
        raise InputError("azimuth_deg must be one finite number: a call traces one plane")
    return f.ravel(), el.ravel()


def _checked(medium: Medium, params: ParameterSet | None, **arguments: float | None) -> Settings:
    if not isinstance(medium, Medium):
        raise InputError(f"medium must be a Medium, got {type(medium).__name__}")
    return Settings.read(params, **arguments)


def _trace(
    medium: Medium,
    launch: _Launch,
    circle: _GreatCircle,
    cfg: Settings,
    time_s: float,
    stop: _Stop,
    params: ParameterSet | None,
) -> list[RayPath]:
    """Trace checked rays, and warn about what the plane neglects."""
    if not launch.elevation_deg.size:
        return []
    rhs = _Equations(medium, launch.freq_hz, circle, time_s)
    fan = _Fan(rhs, _launch_state(rhs, launch.start, launch.elevation_deg), cfg, stop)
    fan.run()
    meta = {
        "solver": "skymamba.raytrace.ray2d",
        "time_s": time_s,
        "stop_alt_km": stop.alt_km,
        "settings": asdict(cfg),
        "parameters": (default_parameters() if params is None else params).fingerprint(),
    }
    rays = _paths(fan, launch, circle, meta)
    _warn_across(rays, cfg.max_sideways_km)
    _warn_dispersion(rays, cfg.max_dispersion_error)
    return rays


def trace_plane(  # noqa: PLR0913 - every argument after the angles is a keyword
    medium: Medium,
    freq_hz: npt.ArrayLike,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    tx_alt_km: float = 0.0,
    time_s: float = 0.0,
    max_path_km: float | None = None,
    step_km: float | None = None,
    tol: float | None = None,
    stop_alt_km: float | None = None,
    max_ground_km: float | None = None,
    params: ParameterSet | None = None,
) -> list[RayPath]:
    """Trace rays of several elevations and frequencies in one great-circle plane; the ionosphere stands still at ``time_s``.

    Parameters
    ----------
    medium
        The ionosphere. Only the density and its gradient are used, and of the gradient only the part in the plane.
    freq_hz, elevation_deg
        Wave frequencies, and launch angles above the horizon: above 0, at most 90. They broadcast; the rays come back in the flat (row by
        row) order of the broadcast shape. A ray does not depend on what else is traced with it (to the last bit, if the medium gives the
        same numbers in any batch), and one call for many rays takes less time.
    azimuth_deg
        Direction of the plane, clockwise from north.
    tx_lat_deg, tx_lon_deg, tx_alt_km
        Transmitter. The medium gets longitudes within -180 to 180, and the rays have them so.
    time_s
        Time given to the medium.
    max_path_km
        Longest group path (None: ``ray2d.max_path_km``).
    step_km
        Longest step (None: ``ray2d.max_step_km``). Lower it for structures narrower than a few steps along the ray.
    tol
        Error allowed in one step, km (None: ``ray2d.tol_km``).
    stop_alt_km
        End the ray the first time it passes this height, upwards or downwards.
    max_ground_km
        End a ray (``MAX_LENGTH``) once it is this far from the transmitter, measured on the ground: a ray caught between two layers can
        take most of the time of a call. The other rays do not change.
    params
        Settings (None: the shipped ones). Arguments win over them.

    Returns
    -------
    list of RayPath
        One per ray. The status says how it ended: ``GROUND``, ``TARGET_HEIGHT``, ``PENETRATED`` (out of the top of the medium),
        ``LEFT_GRID`` (out of a side), ``MAX_LENGTH`` or ``FAILED``. ``meta["sideways_km"]`` estimates how far the neglected gradient
        across the plane would have pushed the ray. ``meta["apex_km"]`` is the greatest height, at the turning point itself, which lies
        between two points of the path. ``meta["dispersion_error"]`` is the largest ``|p^2 - n^2|``.

    Raises
    ------
    InputError
        For a bad argument, and for a medium that gives a negative density or a density without gradient.
    GridError
        For a transmitter or a time outside the medium, even if the rays would fly into it.

    Warns
    -----
    AccuracyWarning
        If the neglected gradient pushes a ray by more than ``ray2d.max_sideways_km``, or if ``dispersion_error`` exceeds
        ``ray2d.max_dispersion_error``: the density and the gradient of the medium do not belong together, for example at a jump.
    """
    cfg = _checked(medium, params, max_path_km=max_path_km, max_step_km=step_km, tol_km=tol)
    tx = Transmitter(float(tx_lat_deg), float(tx_lon_deg), float(tx_alt_km))
    if stop_alt_km is not None and not (stop_alt_km > 0 and stop_alt_km != tx.alt_km):
        raise InputError("stop_alt_km must be positive and not the height of the transmitter")
    if max_ground_km is not None and not max_ground_km > 0:
        raise InputError(f"max_ground_km must be positive, got {max_ground_km}")
    f, el = _launches(freq_hz, elevation_deg, azimuth_deg)
    launch = _Launch(f, el, [float(azimuth_deg)] * el.size, [tx] * el.size)
    return _trace(
        medium,
        launch,
        _GreatCircle.leaving(tx, float(azimuth_deg)),
        cfg,
        float(time_s),
        _Stop(stop_alt_km, max_ground_km),
        params,
    )


def trace_each(
    medium: Medium,
    freq_hz: npt.ArrayLike,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    *,
    tx_lat_deg: npt.ArrayLike,
    tx_lon_deg: npt.ArrayLike,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> list[RayPath]:
    """Trace rays that each start at their own place on the ground, in their own direction: the next hops of many rays, for example.

    Parameters
    ----------
    medium, time_s, params
        As for `trace_plane`.
    freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg
        One value for each ray; they broadcast.

    Returns
    -------
    list of RayPath
        In the flat order of the broadcast shape. Each ray is the one that `trace_plane` gives, to rounding errors, with the same errors and
        warnings.
    """
    cfg = _checked(medium, params)
    try:
        f, el, az, lat, lon = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg))
        )
    except ValueError as e:
        raise InputError(f"frequencies, angles and places do not broadcast: {e}") from e
    f, el = _launches(f, el, 0.0)
    if not np.isfinite(az).all():
        raise InputError("azimuth_deg must be finite")
    start = [Transmitter(la, lo, 0.0) for la, lo in zip(lat.ravel().tolist(), lon.ravel().tolist(), strict=True)]
    azimuth = az.ravel().tolist()
    if not start:
        return []
    circle = _GreatCircle.one_each([_GreatCircle.leaving(tx, a) for tx, a in zip(start, azimuth, strict=True)])
    return _trace(medium, _Launch(f, el, azimuth, start), circle, cfg, float(time_s), _Stop(), params)


__all__ = ["trace_each", "trace_plane"]
