# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Rays in three dimensions on a spherical Earth, without the magnetic field.

The equations are Hamilton's for ``H = (p^2 - n^2) / 2`` with ``n^2 = 1 - X`` and ``X = (fp/f)^2`` (Haselgrove 1955; Budden 1985, The
Propagation of Radio Waves, chapter 14), in Earth-centred Cartesian axes and with the group path ``tau`` as the variable:

.. math:: dr/d\tau = p, \qquad dp/d\tau = -\nabla X / 2

``p`` is the refractive index times the wave-normal direction. Nothing is divided by ``n``, so a turning point needs no special care,
at vertical incidence too. Phase path (``n^2``) and geometric length (``|p|``) are integrated with the ray.

All rays of a fan advance together, each with its own step, by the 5(4) pair of Dormand and Prince (1980, J. Comput. Appl. Math. 6, 19).
Error control cannot notice a layer that no step has touched. A step therefore ends just inside the next layer that the medium declares
(`skymamba.contracts.ThinLayer`) and stays within a fraction of its scales there, in height and along the ground. Everywhere a step has
a largest length, ``ray3d.max_step_km``, and a largest change of height, ``ray3d.max_height_step_km``.

**Limit:** a medium that declares nothing is looked at only at these steps, and a layer or wall much thinner than them can then be
passed without a sign.

The settings are in ``defaults/raytrace.toml``, section ``[ray3d]``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, MediumState, Mode, RayPath, RayStatus, thin_layers
from ..errors import AccuracyWarning, ConfigError, GridError, InputError
from ..parameters import ParameterSet, default_parameters
from ..units import plasma_frequency_hz
from . import _geometry as geo
from ._steps import BoolArray, LayerSteps, Motion, Rhs, dormand_prince, first_passage, step_factor, turning_height

IntArray = npt.NDArray[np.int64]
_NEGATIVE_X = -1e-6  # rounding of an interpolated density passes, a negative density does not

# columns of the state of a ray
_R, _P, _PHASE, _LENGTH = slice(0, 3), slice(3, 6), 6, 7
_N_STATE = 8

_RUNNING = -1
_STATUS = (
    RayStatus.GROUND,
    RayStatus.TARGET_HEIGHT,
    RayStatus.PENETRATED,
    RayStatus.LEFT_GRID,
    RayStatus.MAX_LENGTH,
    RayStatus.FAILED,
)
_CODE = {s: i for i, s in enumerate(_STATUS)}


@dataclass(frozen=True)
class Settings:
    """Settings of the solver; ``defaults/raytrace.toml`` explains each."""

    max_step_km: float
    max_height_step_km: float
    thin_layer_fraction: float
    tol_km: float
    direction_scale_km: float
    min_step_km: float
    edge_tol_km: float
    landing_tol_km: float
    max_path_km: float
    max_steps: int
    max_dispersion_error: float
    field_step_km: float

    @classmethod
    def read(cls, params: ParameterSet | None = None, **arguments: float | None) -> Settings:
        """Take the values from ``params`` (None: the shipped ones); arguments that are not None win."""
        p = default_parameters() if params is None else params
        values = {f.name: p.number(f"ray3d.{f.name}") for f in fields(cls)}
        for name, value in values.items():
            if not (np.isfinite(value) and value > 0):
                raise ConfigError(f"ray3d.{name} must be positive, got {value}")
        for name, given in arguments.items():
            if given is not None:
                values[name] = _positive(name, given)
        return replace(cls(**values), max_steps=int(values["max_steps"]))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Source:
    """Where, when and at what frequency the rays start."""

    freq_hz: float
    lat_deg: float
    lon_deg: float
    alt_km: float = 0.0
    time_s: float = 0.0

    def __post_init__(self) -> None:
        _positive("freq_hz", self.freq_hz)
        if not np.all(np.isfinite([self.lat_deg, self.lon_deg, self.alt_km, self.time_s])):
            raise InputError("transmitter position and time must be finite")
        if not -180.0 <= self.lon_deg <= 360.0:  # noqa: PLR2004 - both conventions are kept as they come
            object.__setattr__(self, "lon_deg", self.lon_deg - 360.0 * np.ceil((self.lon_deg - 180.0) / 360.0))
        if abs(self.lat_deg) > 90.0:  # noqa: PLR2004 - a latitude
            raise InputError(f"tx_lat_deg must be between -90 and 90, got {self.lat_deg}")
        if self.alt_km < 0:
            raise InputError(f"tx_alt_km must not be negative, got {self.alt_km}")


@dataclass
class Ends:
    """Last point of each ray of a fan."""

    state: FloatArray
    """Position (3), momentum (3), phase path, geometric length."""
    tau_km: FloatArray
    code: IntArray
    """Index into the statuses."""
    dispersion_error: FloatArray
    """Largest ``|p^2 - n^2|`` met: it grows if the density and its gradient disagree."""
    apex_km: FloatArray
    """Greatest height reached, at the turning point and not at the nearest step."""
    singular: BoolArray
    """Rays that stopped inside the medium because the equations have no solution further on."""

    def has(self, status: RayStatus) -> BoolArray:
        """Which rays ended this way."""
        return np.asarray(self.code == _CODE[status])


def _positive(name: str, value: float) -> float:
    if not (np.isfinite(value) and value > 0):
        raise InputError(f"{name} must be positive, got {value}")
    return float(value)


class Equations:
    """Right-hand side for a batch of rays; NaN where the medium is not defined.

    The state of a ray is position (3), momentum (3), phase path and geometric length, and the variable is the group path. A subclass
    for another wave keeps these columns and may add its own.
    """

    mode = Mode.ISOTROPIC
    solver = "skymamba.raytrace.ray3d"
    n_state = _N_STATE
    singular = "the equations of the ray have no solution further on"

    def __init__(self, medium: Medium, source: Source, cfg: Settings) -> None:
        self.medium, self.source, self.cfg = medium, source, cfg
        self.x_per_ne = float(plasma_frequency_hz(1.0)) ** 2 / source.freq_hz**2

    def freqs_hz(self, n: int) -> list[float]:
        """Wave frequency of each of the ``n`` rays of a fan."""
        return [self.source.freq_hz] * n

    def look(self, r: FloatArray) -> tuple[FloatArray, FloatArray, MediumState, geo.Basis]:
        """X, its Cartesian gradient per km, the state of the medium, and the local axes."""
        lat, lon, alt = geo.to_spherical(r, self.source.lon_deg)
        m = self.medium.state(lat, lon, alt, self.source.time_s)
        x = self.x_per_ne * m.ne_m3
        if np.any(x < _NEGATIVE_X):
            raise InputError(f"the medium gives a negative density, down to {np.nanmin(m.ne_m3):.3g} m^-3")
        no_slope = ~np.isfinite(m.grad_ne_m3_km).all(axis=-1)
        # after a stage outside the medium the next one has no position (NaN)
        if np.any(np.isfinite(x) & no_slope & np.isfinite(alt)):
            raise InputError("the medium gives a density without its gradient (NaN)")
        basis = geo.enu_basis(lat, lon)
        return x, self.x_per_ne * geo.enu_to_cartesian(m.grad_ne_m3_km, basis), m, basis

    def index_squared(self, x: float, state: MediumState, direction_enu: FloatArray) -> FloatArray:
        """Square of the refractive index at the transmitter for wave normals (n, 3); zero or less where no wave leaves."""
        del state
        return np.full(len(direction_enu), 1.0 - x)

    def start(self, direction_enu: FloatArray) -> FloatArray:
        """States of rays that leave the transmitter with these wave normals (n, 3)."""
        s = self.source
        r0 = geo.to_cartesian(s.lat_deg, s.lon_deg, s.alt_km)
        x, _, state, _ = self.look(r0[None])
        if not np.isfinite(x[0]):
            place = f"({s.lat_deg}, {s.lon_deg}, {s.alt_km} km) at time_s = {s.time_s:g}"
            raise GridError(f"the transmitter {place} is outside the medium")
        n2 = self.index_squared(float(x[0]), state, direction_enu)
        if not np.all(n2 > 0):
            raise InputError(f"no wave leaves the transmitter: the plasma frequency there is too high for {s.freq_hz} Hz")
        y = np.zeros((len(direction_enu), self.n_state))
        direction = geo.enu_to_cartesian(direction_enu, geo.enu_basis(s.lat_deg, s.lon_deg))
        y[:, _R], y[:, _P] = r0, np.sqrt(n2)[:, None] * direction
        return y

    def __call__(self, y: FloatArray) -> FloatArray:
        """Derivative of the state with respect to the group path."""
        x, grad, _, _ = self.look(y[:, _R])
        out = np.empty_like(y)
        out[:, _R] = y[:, _P]
        out[:, _P] = -0.5 * grad
        out[:, _PHASE] = 1.0 - x
        out[:, _LENGTH] = np.sqrt(np.einsum("ij,ij->i", y[:, _P], y[:, _P]))
        return out

    def acceleration(self, y: FloatArray, rate: FloatArray) -> FloatArray:
        """Second derivative of the position with the group path, 1/km."""
        del y
        return rate[:, _P]

    def dispersion_error(self, rate: FloatArray) -> FloatArray:
        """``|p^2 - n^2|`` from the derivative of the state."""
        return np.asarray(np.abs(rate[:, _PHASE] - rate[:, _LENGTH] ** 2))

    def phase_change(self, y: FloatArray) -> FloatArray:
        """Change of the phase path when X grows by 1 everywhere, per km of group path (n)."""
        return np.full(len(y), -0.5)

    def per_point(self, y: FloatArray) -> dict[str, FloatArray]:
        """What to report in ``meta`` at every point of a path."""
        del y
        return {}


def _motion(y: FloatArray, rate: FloatArray) -> Motion:
    """Height and its rate of change with the group path."""
    r = np.linalg.norm(y[:, _R], axis=1)
    return r - RE_KM, np.einsum("ij,ij->i", y[:, _R], rate[:, _R]) / r


@dataclass
class _Crossing:
    """Rays whose step ``h`` passes a height; the exact points are found together after the main loop."""

    ray: IntArray
    y: FloatArray
    k1: FloatArray
    h: FloatArray
    above: BoolArray
    level_km: FloatArray


def _land(rhs: Rhs, c: _Crossing, tol_km: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Shorten each crossing step until it ends on its level: Newton on the step length, kept inside a bracket.

    Returns the last states, their rates and the lengths of the steps.
    """
    n_iter = 60  # bisection alone gets from 5 km to 1e-17 km
    lo, hi, h = np.zeros_like(c.h), c.h.copy(), c.h.copy()
    y, k = c.y.copy(), c.k1.copy()
    todo = np.arange(h.size)
    for _ in range(n_iter):
        y[todo], rate, _ = dormand_prince(rhs, c.y[todo], c.k1[todo], h[todo, None])
        k[todo] = rate
        alt, climb = _motion(y[todo], rate)
        miss = alt - c.level_km[todo]
        same = (miss >= 0) == c.above[todo]
        lo[todo] = np.where(same, h[todo], lo[todo])
        hi[todo] = np.where(same, hi[todo], h[todo])
        going = np.abs(miss) > tol_km
        todo, miss, climb = todo[going], miss[going], climb[going]
        if not todo.size:
            break
        newton = h[todo] - miss / np.where(climb == 0, np.inf, climb)
        inside = (newton > lo[todo]) & (newton < hi[todo])
        h[todo] = np.where(inside, newton, 0.5 * (lo[todo] + hi[todo]))
    return y, k, h


class Fan:
    """The rays of one call, from launch to end."""

    def __init__(
        self,
        rhs: Equations,
        y0: FloatArray,
        cfg: Settings,
        stop_alt_km: float | None,
        keep: bool,
        max_ground_km: float | None = None,
    ) -> None:
        n = len(y0)
        self.rhs, self.cfg, self.keep = rhs, cfg, keep
        self.farthest_cos = -np.inf if max_ground_km is None or max_ground_km >= np.pi * RE_KM else np.cos(max_ground_km / RE_KM)
        self.above_tx = y0[:, _R] / np.linalg.norm(y0[:, _R], axis=1, keepdims=True)
        self.layers = LayerSteps(thin_layers(rhs.medium), cfg.thin_layer_fraction, cfg.max_height_step_km)
        self.levels = [(0.0, _CODE[RayStatus.GROUND])]
        if stop_alt_km is not None:
            self.levels.append((stop_alt_km, _CODE[RayStatus.TARGET_HEIGHT]))
        self.ends = Ends(
            y0.copy(),
            np.zeros(n),
            np.full(n, _RUNNING),
            np.zeros(n),
            np.linalg.norm(y0[:, _R], axis=1) - RE_KM,
            np.zeros(n, dtype=bool),
        )
        self.crossings: list[_Crossing] = []
        self.points: list[tuple[IntArray, FloatArray, FloatArray]] = [(np.arange(n), np.zeros(n), y0.copy())]
        # rays still under way
        self.ray = np.arange(n)
        self.y, self.tau = y0.copy(), np.zeros(n)
        self.k1 = rhs(y0) if n else y0.copy()
        self.h = np.full(n, cfg.max_step_km)
        self.may_grow = np.ones(n, dtype=bool)

    def run(self) -> Ends:
        """Advance every ray to its end."""
        for _ in range(self.cfg.max_steps):
            if not self.ray.size:
                break
            self._advance()
        self._finish(np.ones(self.ray.size, dtype=bool), RayStatus.FAILED)
        self._land_all()
        return self.ends

    def _advance(self) -> None:
        cfg = self.cfg
        start = _motion(self.y, self.k1)
        bend = level = np.zeros(self.ray.size)
        if self.layers.any_declared:
            bend = self._bend(start)
            level = np.sqrt(np.maximum(self.k1[:, _LENGTH] ** 2 - start[1] ** 2, 0.0))
        longest = np.minimum(cfg.max_step_km, self.layers.longest(start, bend, level))
        h = np.minimum(np.minimum(self.h, longest), cfg.max_path_km - self.tau)
        with np.errstate(invalid="ignore"):
            new, k7, err = dormand_prince(self.rhs, self.y, self.k1, h[:, None])
        size = self._error_size(err)
        outside = ~np.isfinite(size) | ~np.isfinite(k7).all(axis=1)
        ok = ~outside & ((size <= 1.0) | (h <= cfg.min_step_km))
        at_edge = outside & (h <= cfg.edge_tol_km)

        factor = step_factor(np.where(outside, np.nan, size))
        factor = np.where(self.may_grow | ~ok, factor, np.minimum(factor, 1.0))
        self.h = np.maximum(h * factor, cfg.min_step_km)
        self.may_grow = ok

        end = _motion(new, k7)
        crossed = self._note_crossings(ok, h, start, end)
        go = ok & ~crossed
        self._note_apex(self.ray[go], (start[0][go], start[1][go]), (end[0][go], end[1][go]), h[go])
        self._accept(go, new, k7, h)
        done = go & (cfg.max_path_km - self.tau <= cfg.min_step_km)
        if self.farthest_cos > -np.inf:
            r = self.y[:, _R]
            ahead = np.einsum("ij,ij->i", r, self.above_tx[self.ray])
            done |= go & (ahead <= self.farthest_cos * np.linalg.norm(r, axis=1))
        self._finish(done, RayStatus.MAX_LENGTH)
        top = at_edge.copy()
        top[at_edge] = self._through_the_top(self.y[at_edge], self.k1[at_edge])
        self._finish(top, RayStatus.PENETRATED)
        stuck = at_edge & ~top
        stuck[stuck] = self._inside(self.y[stuck], self.k1[stuck])
        self.ends.singular[self.ray[stuck]] = True
        self._finish(stuck, RayStatus.FAILED)
        self._finish(at_edge & ~top & ~stuck, RayStatus.LEFT_GRID)
        self._keep_only(~(crossed | done | at_edge))

    def _bend(self, motion: Motion) -> FloatArray:
        """Second derivative of the height with the group path, 1/km."""
        rise = np.einsum("ij,ij->i", self.y[:, _R], self.rhs.acceleration(self.y, self.k1))
        return np.asarray((rise + self.k1[:, _LENGTH] ** 2 - motion[1] ** 2) / (motion[0] + RE_KM))

    def _error_size(self, err: FloatArray) -> FloatArray:
        """Largest error of a step in units of the tolerance; a direction error counts as the distance it causes."""
        size = np.abs(err)
        size[:, _P] *= self.cfg.direction_scale_km
        return np.asarray(size.max(axis=1) / self.cfg.tol_km)

    def _note_crossings(self, ok: BoolArray, h: FloatArray, start: Motion, end: Motion) -> BoolArray:
        """Set aside the rays that pass the ground or the target height in this step."""
        crossed = np.zeros(ok.size, dtype=bool)
        for level, code in reversed(self.levels):  # the target height comes first on the way down
            above = (start[0] >= level) | (level == 0)  # a ray that starts on the ground is above it, whatever the rounding
            within = first_passage(start, end, h, above, level)
            here = np.flatnonzero(ok & ~crossed & np.isfinite(within))
            if here.size:
                crossed[here] = True
                ray = self.ray[here]
                self.ends.code[ray] = code
                self.ends.tau_km[ray] = self.tau[here]
                levels = np.full(here.size, level)
                self.crossings.append(_Crossing(ray, self.y[here], self.k1[here], within[here], above[here], levels))
        return crossed

    def _note_apex(self, ray: IntArray, start: Motion, end: Motion, h: FloatArray) -> None:
        """Raise the greatest height of rays by what they reach in a step."""
        top = np.fmax(end[0], turning_height(start, end, h)[1])
        self.ends.apex_km[ray] = np.maximum(self.ends.apex_km[ray], top)

    def _accept(self, go: BoolArray, new: FloatArray, k7: FloatArray, h: FloatArray) -> None:
        self.y[go], self.k1[go] = new[go], k7[go]
        self.tau[go] += h[go]
        ray = self.ray[go]
        wrong = self.rhs.dispersion_error(k7[go])
        self.ends.dispersion_error[ray] = np.maximum(self.ends.dispersion_error[ray], wrong)
        if self.keep:
            self.points.append((ray, self.tau[go], new[go]))

    def _through_the_top(self, y: FloatArray, rate: FloatArray) -> BoolArray:
        """True where a ray at the edge of the medium climbs and the medium also ends straight above it."""
        if not len(y):
            return np.zeros(0, dtype=bool)
        climb = _motion(y, rate)[1]
        r = y[:, _R]
        above = r * (1.0 + 2.0 * self.cfg.edge_tol_km / np.linalg.norm(r, axis=1))[:, None]
        with np.errstate(invalid="ignore"):
            return np.asarray((climb > 0) & ~np.isfinite(self.rhs.look(above)[0]))

    def _inside(self, y: FloatArray, rate: FloatArray) -> BoolArray:
        """True where the medium goes on beyond the point where a ray stopped, so that its edge is not the reason."""
        if not len(y):
            return np.zeros(0, dtype=bool)
        way = rate[:, _R] / np.maximum(rate[:, _LENGTH], 1e-300)[:, None]
        with np.errstate(invalid="ignore"):
            return np.isfinite(self.rhs.look(y[:, _R] + 2.0 * self.cfg.edge_tol_km * way)[0])

    def _finish(self, which: BoolArray, status: RayStatus) -> None:
        ray = self.ray[which]
        self.ends.code[ray] = _CODE[status]
        self.ends.state[ray], self.ends.tau_km[ray] = self.y[which], self.tau[which]

    def _keep_only(self, which: BoolArray) -> None:
        if not which.all():
            for name in ("ray", "y", "tau", "k1", "h", "may_grow"):
                setattr(self, name, getattr(self, name)[which])

    def _land_all(self) -> None:
        if not self.crossings:
            return
        c = _Crossing(*(np.concatenate([getattr(x, f.name) for x in self.crossings]) for f in fields(_Crossing)))
        y, rate, h = _land(self.rhs, c, self.cfg.landing_tol_km)
        self._note_apex(c.ray, _motion(c.y, c.k1), _motion(y, rate), h)
        self.ends.state[c.ray] = y
        self.ends.tau_km[c.ray] += h
        if self.keep:
            self.points.append((c.ray, self.ends.tau_km[c.ray], y))


def launch(
    medium: Medium,
    source: Source,
    direction_enu: FloatArray,
    cfg: Settings,
    *,
    stop_alt_km: float | None = None,
    keep: bool = False,
    equations: Callable[[Medium, Source, Settings], Equations] = Equations,
    max_ground_km: float | None = None,
) -> Fan:
    """Trace rays launched along unit vectors (n, 3) and return the finished fan (its ``ends``, and its ``points`` if ``keep``).

    A ray that is ``max_ground_km`` from the transmitter, along the ground, ends there.
    """
    if not isinstance(medium, Medium):
        raise InputError(f"medium must be a Medium, got {type(medium).__name__}")
    rhs = equations(medium, source, cfg)
    fan = Fan(rhs, rhs.start(direction_enu), cfg, stop_alt_km, keep, max_ground_km)
    fan.run()
    return fan


def launch_angles(
    elevation_deg: npt.ArrayLike, azimuth_deg: npt.ArrayLike, tx_alt_km: float = 0.0
) -> tuple[FloatArray, FloatArray]:
    """Check and broadcast launch angles to two flat arrays."""
    try:
        el, az = np.broadcast_arrays(np.asarray(elevation_deg, dtype=float), np.asarray(azimuth_deg, dtype=float))
    except ValueError as e:
        raise InputError(f"elevation_deg and azimuth_deg do not broadcast: {e}") from e
    if not np.all(np.abs(el) <= 90.0):  # noqa: PLR2004 - the zenith
        raise InputError("elevation_deg must be between -90 and 90")
    if tx_alt_km == 0 and np.any(el <= 0):
        raise InputError("elevation_deg must be above 0 for a transmitter on the ground")
    if not np.all(np.isfinite(az)):
        raise InputError("azimuth_deg must be finite")
    return el.ravel(), az.ravel()


def _paths(fan: Fan, source: Source, el: FloatArray, az: FloatArray, meta: dict[str, Any]) -> list[RayPath]:
    """Sort the points of a fan by ray and turn them into `RayPath`."""
    ray = np.concatenate([p[0] for p in fan.points])
    order = np.argsort(ray, kind="stable")
    tau = np.concatenate([p[1] for p in fan.points])[order]
    y: FloatArray = np.concatenate([p[2] for p in fan.points])[order]
    lat, lon, alt = geo.to_spherical(y[:, _R], source.lon_deg)
    p = geo.cartesian_to_enu(y[:, _P], geo.enu_basis(lat, lon))
    n = np.linalg.norm(p, axis=1, keepdims=True)
    direction = np.where(n > 0, p / np.where(n > 0, n, 1.0), [0.0, 0.0, 1.0])
    extra = fan.rhs.per_point(y)
    cuts = np.cumsum(np.bincount(ray, minlength=el.size))[:-1]
    columns = [np.split(v, cuts) for v in (lat, lon, alt, direction, y[:, _LENGTH], tau, y[:, _PHASE])]
    own_points = {name: np.split(v, cuts) for name, v in extra.items()}
    freqs = fan.rhs.freqs_hz(el.size)
    out = []
    for i, (la, lo, al, d, length, group, phase) in enumerate(zip(*columns, strict=True)):
        status = _STATUS[fan.ends.code[i]]
        own: dict[str, Any] = {
            "elevation_deg": float(el[i]),
            "azimuth_deg": float(az[i]),
            "apex_km": float(fan.ends.apex_km[i]),
            "dispersion_error": float(fan.ends.dispersion_error[i]),
        }
        own |= {name: v[i] for name, v in own_points.items()}
        if status is RayStatus.FAILED:
            stuck = fan.ends.singular[i]
            own["reason"] = fan.rhs.singular if stuck else f"not finished after {fan.cfg.max_steps} steps"
        out.append(RayPath(freqs[i], fan.rhs.mode, status, la, lo, al, d, length, group, phase, meta | own))
    return out


def _check_dispersion(ends: Ends, limit: float) -> None:
    bad = ends.dispersion_error > limit
    if bad.any():
        text = (
            f"{bad.sum()} of {bad.size} rays met a density that does not follow from its gradient (a jump, or a wrong gradient)"
        )
        worst = f"|p^2 - n^2| reaches {float(np.max(ends.dispersion_error)):.2g}, ray3d.max_dispersion_error is {limit:g}"
        warnings.warn(f"{text}: {worst}", AccuracyWarning, stacklevel=4)


def trace_with(
    equations: Callable[[Medium, Source, Settings], Equations],
    medium: Medium,
    source: Source,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    cfg: Settings,
    stop_alt_km: float | None,
    params: ParameterSet | None,
    max_ground_km: float | None = None,
) -> list[RayPath]:
    """Trace a fan with the given equations; the arguments are explained in `trace`, and ``max_ground_km`` in `launch`."""
    if stop_alt_km is not None and _positive("stop_alt_km", stop_alt_km) == source.alt_km:
        raise InputError("stop_alt_km is the height of the transmitter")
    el, az = launch_angles(elevation_deg, azimuth_deg, source.alt_km)
    if not el.size:
        return []
    way, options = geo.direction_enu(el, az), {"stop_alt_km": stop_alt_km, "max_ground_km": max_ground_km}
    fan = launch(medium, source, way, cfg, keep=True, equations=equations, **options)
    _check_dispersion(fan.ends, cfg.max_dispersion_error)
    meta = {
        "solver": fan.rhs.solver,
        "tx_lat_deg": source.lat_deg,
        "tx_lon_deg": source.lon_deg,
        "tx_alt_km": source.alt_km,
        "time_s": source.time_s,
        "stop_alt_km": stop_alt_km,
        "settings": asdict(cfg),
        "parameters": (default_parameters() if params is None else params).fingerprint(),
    }
    return _paths(fan, source, el, az, meta)


def trace(  # noqa: PLR0913 - every argument after the angles is a keyword
    medium: Medium,
    freq_hz: float,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    tx_alt_km: float = 0.0,
    time_s: float = 0.0,
    max_path_km: float | None = None,
    step_km: float | None = None,
    tol: float | None = None,
    stop_alt_km: float | None = None,
    params: ParameterSet | None = None,
) -> list[RayPath]:
    """Trace a fan of rays through an ionosphere that stands still at ``time_s``.

    Parameters
    ----------
    medium
        The ionosphere. Only the density and its gradient are used.
    freq_hz
        Wave frequency.
    elevation_deg, azimuth_deg
        Launch angles: above the horizon, and clockwise from north. The elevation is above 0 and at most 90 on the ground, and from
        -90 to 90 for a transmitter above it. They broadcast; the rays come back in the flat (row by row) order of the broadcast shape.
    tx_lat_deg, tx_lon_deg, tx_alt_km
        Transmitter. A longitude outside -180 to 360 is brought to -180 to 180.
    time_s
        Time given to the medium.
    max_path_km
        Longest group path (None: ``ray3d.max_path_km``).
    step_km
        Longest step (None: ``ray3d.max_step_km``). Lower it for structures narrower than a few steps along the ray.
    tol
        Error allowed in one step, km (None: ``ray3d.tol_km``).
    stop_alt_km
        End the ray the first time it passes this height, upwards or downwards.
    params
        Settings (None: the shipped ones). Arguments win over them.

    Returns
    -------
    list of RayPath
        One per ray. The status says how it ended: ``GROUND``, ``TARGET_HEIGHT``, ``PENETRATED`` (out of the top of the medium),
        ``LEFT_GRID`` (out of a side), ``MAX_LENGTH`` or ``FAILED``. ``meta["apex_km"]`` is the greatest height, at the turning point
        itself, which lies between two points of the path. ``meta["dispersion_error"]`` is the largest ``|p^2 - n^2|``.

    Raises
    ------
    InputError
        For a bad argument, and for a medium that gives a negative density or a density without gradient.
    GridError
        For a transmitter or a time outside the medium, even if the rays would fly into it.

    Warns
    -----
    AccuracyWarning
        If ``dispersion_error`` exceeds ``ray3d.max_dispersion_error``: the density and the gradient of the medium do not belong
        together, for example at a jump in density.

    Notes
    -----
    Longitudes are within 180 degrees of the transmitter, so that a path does not jump at the date line: from 179 east a ray may end at
    189. The medium is asked with the same longitudes and must take them modulo 360 if it depends on longitude.
    """
    source = Source(float(freq_hz), float(tx_lat_deg), float(tx_lon_deg), float(tx_alt_km), float(time_s))
    cfg = Settings.read(params, max_path_km=max_path_km, max_step_km=step_km, tol_km=tol)
    return trace_with(Equations, medium, source, elevation_deg, azimuth_deg, cfg, stop_alt_km, params)


def trace_one(medium: Medium, freq_hz: float, elevation_deg: float, azimuth_deg: float, **options: Any) -> RayPath:
    """Trace one ray; the options are those of `trace`."""
    rays = trace(medium, freq_hz, elevation_deg, azimuth_deg, **options)
    if len(rays) != 1:
        raise InputError(f"trace_one takes one elevation and one azimuth, got {len(rays)} rays")
    return rays[0]


__all__ = ["trace", "trace_one"]
