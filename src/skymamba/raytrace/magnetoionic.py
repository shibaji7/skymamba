# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Rays of the O and X waves in three dimensions, in a plasma without collisions and with the magnetic field.

The ray (the way of the energy) differs from the wave normal here. As in `skymamba.raytrace.ray3d`, ``p`` is the refractive index times
the wave normal, and the equations are Hamilton's (Haselgrove 1955; Budden 1985, The Propagation of Radio Waves, chapter 14). ``H`` is
zero where the Appleton-Hartree equation holds. With ``X = (fp/f)^2``, the vector ``Y`` of length ``fB/f`` along the field,
``b = (p . Y)^2`` and

.. math:: M = \tfrac12 \left(Y^2 + b + \sqrt{(Y^2 - b)^2 + 4 b (1 - X)}\right)

the two waves have

.. math::
    H_O = \tfrac12 \left(p^2 - 1 + X - X b / M\right), \qquad
    H_X = \tfrac12 \left((1 - X - Y^2)(p^2 - 1 + X) + X M\right)

**Why this form.** The usual equation gives ``n^2`` for a direction, ``p / |p|``, which has no meaning at reflection where ``p = 0``. The
polynomial in ``p`` of the cold plasma has no such trouble, but both waves are roots of it, and where the plasma begins they are one double
root with a vanishing derivative. Written for ``(p^2 - 1 + X) / X`` instead, the polynomial keeps two different roots down to ``X = 0``.
Those are the two functions above. So

- nothing is divided by ``n``: reflection is regular, at vertical incidence and at the spitze of the O wave too;
- the two waves stay apart where they enter and leave the plasma, and in free space both give straight rays;
- the resonance ``X = 1 - Y^2`` is a zero of a factor and not a pole.

Only one point is singular: ``X = 1`` with the wave normal along the field, where the O wave meets the Z mode. A ray that runs exactly
into it ends as ``FAILED``. (There a part of a real wave goes on as Z mode, which rays do not describe.)

The variable is the group path: ``dr/dtau = H_p / T`` and ``dp/dtau = -H_r / T`` with ``T = p . H_p + 2 X H_X + Y . H_Y``, the rate of
the group path. Phase path is the integral of ``p . dr``, that is of ``n cos(alpha) ds`` with the angle alpha between ray and wave normal.

**The gradient of the field** is not part of a medium. It is found from central differences over ``ray3d.field_step_km`` on each
side, at the points where there is plasma. In a dipole field at 8 MHz, leaving it out moved landing points by 0.1 to 0.5 km, and steps
from 0.1 to 10 km changed them by less than 1 cm.

**The way back** of a ray is the same way, for either wave, because the index has the same value for opposite wave normals. The field need
not be reversed for that; reversing it matters for the polarisation only.

**Limits.** No collisions (absorption along the finished ray is `skymamba.absorption`). The X wave is refused where the frequency is not
above the gyrofrequency in the plasma: it is then the whistler, or another branch beyond a resonance. The O wave has no such limit.

The settings are in ``defaults/raytrace.toml``, section ``[ray3d]``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, MediumState, Mode, RayPath
from ..errors import InputError
from ..parameters import ParameterSet
from ..physics.appleton_hartree import refractive_index_squared
from ..units import gyrofrequency_hz
from . import _geometry as geo
from .ray3d import Equations, Settings, Source, trace_with

_R, _P, _PHASE, _LENGTH, _MISFIT, _FREQ = slice(0, 3), slice(3, 6), 6, 7, 8, 9
_NO_PLASMA_X = 1e-10  # below this the bending by the field, X Y times its relative gradient, is far below rounding
_NO_FIELD_Y2 = 1e-100  # the square of a weaker field is lost in rounding


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.asarray(np.einsum("ij,ij->i", a, b))


class Slopes(NamedTuple):
    """Derivatives of H at a batch of points."""

    x: FloatArray
    """With X (n)."""
    p: FloatArray
    """With the momentum (n, 3)."""
    y: FloatArray
    """With the vector Y (n, 3)."""
    misfit: FloatArray
    """``p^2 - n^2`` (n): zero on a ray."""


def hamiltonian(mode: Mode, x: FloatArray, y: FloatArray, p: FloatArray) -> Slopes:
    """Slopes of ``H_O`` or ``H_X`` (top of the module) for X (n), Y (n, 3) and the momentum (n, 3)."""
    y2, p2, py = _dot(y, y), _dot(p, p), _dot(p, y)
    b, room, g = py**2, 1.0 - x, p2 - 1.0 + x
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.maximum((y2 - b) ** 2 + 4.0 * b * room, 0.0))
        m = 0.5 * (y2 + b + root)
        m_b, m_y2, m_x = 0.5 * (1.0 + (b - y2 + 2.0 * room) / root), 0.5 * (1.0 + (y2 - b) / root), -b / root
        if mode is Mode.O:
            q = b / m
            q_b, q_y2, q_x = (1.0 - q * m_b) / m, -q * m_y2 / m, -q * m_x / m
            hx = 0.5 * (1.0 - q - x * q_x)
            hp = p - (x * q_b * py)[:, None] * y
            hy = -(x * q_b * py)[:, None] * p - (x * q_y2)[:, None] * y
            misfit = g - x * q
        else:
            k = room - y2
            hx = 0.5 * (k - g + m + x * m_x)
            hp = k[:, None] * p + (x * m_b * py)[:, None] * y
            hy = (x * m_b * py)[:, None] * p + (x * m_y2 - g)[:, None] * y
            misfit = g + x * m / k
    free = y2 < _NO_FIELD_Y2
    if free.any():
        hx, misfit = np.where(free, 0.5, hx), np.where(free, g, misfit)
        hp, hy = np.where(free[:, None], p, hp), np.where(free[:, None], 0.0, hy)
    return Slopes(hx, hp, hy, misfit)


def per_group(h: Slopes, x: FloatArray, field: FloatArray, p: FloatArray) -> FloatArray:
    """The parameter that belongs to H, per km of group path."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(1.0 / (_dot(p, h.p) + 2.0 * x * h.x + _dot(field, h.y)))


class MagnetoionicEquations(Equations):
    """Right-hand side for the O or the X wave. The last column of the state collects ``p^2 - n^2``."""

    solver = "skymamba.raytrace.magnetoionic"
    n_state = 9

    def __init__(self, medium: Medium, source: Source, cfg: Settings) -> None:
        super().__init__(medium, source, cfg)
        self.y_per_t = float(gyrofrequency_hz(1.0)) / source.freq_hz

    def index_squared(self, x: float, state: MediumState, direction_enu: FloatArray) -> FloatArray:
        """From the Appleton-Hartree equation. An X wave above its reflection would be the Z mode and is refused."""
        b = self._field(x + np.zeros(1), state, np.ones(1))[0]
        if x <= _NO_PLASMA_X:
            return np.ones(len(direction_enu))
        strength = float(np.linalg.norm(b))
        limit = 1.0 - strength * self.y_per_t if self.mode is Mode.X else 1.0
        if x >= limit:
            return np.zeros(len(direction_enu))
        cos = direction_enu @ b / strength if strength > 0 else np.ones(len(direction_enu))
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        return refractive_index_squared(self.source.freq_hz, state.ne_m3[0], mode=self.mode, b_t=strength, theta_deg=angle).real

    def _slower(self, y: FloatArray) -> FloatArray:
        """Frequency of the source as a multiple of that of each ray (n): one here, where all rays have the same."""
        return np.ones(len(y))

    def _field(self, x: FloatArray, state: MediumState, slower: FloatArray) -> FloatArray:
        """The field of the medium, checked; zero where it is not known outside the plasma, as it does nothing there."""
        if state.b_t is None:
            raise InputError("O and X rays need the magnetic field: the medium gives none (b_t)")
        plasma = x > _NO_PLASMA_X
        strength = np.sqrt(np.einsum("ij,ij->i", state.b_t[plasma], state.b_t[plasma]))
        if not np.isfinite(strength).all():
            raise InputError("the medium gives a density without a magnetic field (NaN)")
        ratio = strength * self.y_per_t * slower[plasma]
        if self.mode is Mode.X and np.any(ratio >= 1.0):
            worst = int(np.argmax(ratio))
            freq = self.source.freq_hz / slower[plasma][worst]
            raise InputError(
                f"X rays need a frequency above the gyrofrequency, {ratio[worst] * freq:.4g} Hz in the plasma on their way; "
                f"got {freq:.4g} Hz"
            )
        return np.where(plasma[:, None], state.b_t, np.nan_to_num(state.b_t))

    def _y_and_slopes(
        self, r: FloatArray, x: FloatArray, state: MediumState, basis: geo.Basis, slower: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """The Cartesian vector Y (n, 3) and its derivatives (n, 3, 3), the last axis that of the derivative; zero without plasma."""
        per_t = self.y_per_t * slower
        y = per_t[:, None] * geo.enu_to_cartesian(self._field(x, state, slower), basis)
        slopes = np.zeros((len(r), 3, 3))
        plasma = np.flatnonzero(x > _NO_PLASMA_X)
        if plasma.size:
            shift = self.cfg.field_step_km * np.concatenate([np.eye(3), -np.eye(3)])
            lat, lon, alt = geo.to_spherical(r[plasma, None] + shift, self.source.lon_deg)
            b_t = self.medium.state(lat, lon, alt, self.source.time_s).b_t
            near = per_t[plasma, None, None] * geo.enu_to_cartesian(np.asarray(b_t), geo.enu_basis(lat, lon))
            # next to the edge of a medium only one side counts
            up, down = near[:, :3] - y[plasma, None], y[plasma, None] - near[:, 3:]
            up, down = np.where(np.isfinite(up), up, down), np.where(np.isfinite(down), down, up)
            slopes[plasma] = np.nan_to_num(0.5 * (up + down) / self.cfg.field_step_km).transpose(0, 2, 1)
        return y, slopes

    def __call__(self, y: FloatArray) -> FloatArray:
        """Derivative of the state with respect to the group path."""
        r, p = y[:, _R], y[:, _P]
        x, grad, state, basis = self.look(r)
        slower = self._slower(y)
        x, grad = x * slower**2, grad * (slower**2)[:, None]
        field, field_slopes = self._y_and_slopes(r, x, state, basis, slower)
        h = hamiltonian(self.mode, x, field, p)
        rate = per_group(h, x, field, p)
        out = np.empty_like(y)
        out[:, _R] = h.p * rate[:, None]
        out[:, _P] = -(h.x[:, None] * grad + np.einsum("ni,nij->nj", h.y, field_slopes)) * rate[:, None]
        out[:, _PHASE] = _dot(p, out[:, _R])
        out[:, _LENGTH] = np.sqrt(_dot(out[:, _R], out[:, _R]))
        out[:, _MISFIT] = h.misfit
        return out

    def phase_change(self, y: FloatArray) -> FloatArray:
        """Change of the phase path when X grows by 1 everywhere, per km of group path (n)."""
        x, _, state, basis = self.look(y[:, _R])
        slower = self._slower(y)
        x = x * slower**2
        field = (self.y_per_t * slower)[:, None] * geo.enu_to_cartesian(self._field(x, state, slower), basis)
        h = hamiltonian(self.mode, x, field, y[:, _P])
        return -h.x * per_group(h, x, field, y[:, _P])

    def acceleration(self, y: FloatArray, rate: FloatArray) -> FloatArray:
        """Second derivative of the position, 1/km, from the change of the velocity over 1 mm along the ray."""
        h = 1e-6
        return np.nan_to_num((self(y + h * rate)[:, _R] - rate[:, _R]) / h)

    def dispersion_error(self, rate: FloatArray) -> FloatArray:
        """``|p^2 - n^2|`` from the derivative of the state."""
        return np.asarray(np.abs(rate[:, _MISFIT]))

    def per_point(self, y: FloatArray) -> dict[str, FloatArray]:
        """The refractive index, and the angle between ray and wave normal: 90 degrees at the tip of a spitze, where both turn round."""
        v, p = self(y)[:, _R], y[:, _P]
        angle = np.arctan2(np.linalg.norm(np.cross(v, p), axis=1), _dot(v, p))
        return {"ray_normal_angle_deg": np.degrees(angle), "refractive_index": np.linalg.norm(p, axis=1)}


class _Ordinary(MagnetoionicEquations):
    mode = Mode.O
    singular = "the wave normal is along the magnetic field at X = 1, where the O wave meets the Z mode"


class _Extraordinary(MagnetoionicEquations):
    mode = Mode.X


class _OrdinaryMany(_Ordinary):
    """Rays that each have their own source. The frequency is one more column of the state, so that any part of a fan carries it along."""

    n_state = 10

    def __init__(self, medium: Medium, source: Source, cfg: Settings, freq_hz: FloatArray, sources: Sequence[Source]) -> None:
        super().__init__(medium, source, cfg)
        self.freq_hz, self.sources = freq_hz, sources

    def freqs_hz(self, n: int) -> list[float]:
        del n
        return [float(f) for f in self.freq_hz]

    def _slower(self, y: FloatArray) -> FloatArray:
        return np.asarray(self.source.freq_hz / y[:, _FREQ])

    def start(self, direction_enu: FloatArray) -> FloatArray:
        out = np.zeros((len(direction_enu), self.n_state))
        out[:, _FREQ] = self.freq_hz
        rays: dict[Source, list[int]] = {}
        for i, source in enumerate(self.sources):
            rays.setdefault(source, []).append(i)
        for source, mine in rays.items():
            out[mine, :_FREQ] = equations_for(self.mode)(self.medium, source, self.cfg).start(direction_enu[mine])
        return out

    def __call__(self, y: FloatArray) -> FloatArray:
        out = super().__call__(y)
        out[:, _FREQ] = 0.0
        return out


class _ExtraordinaryMany(_OrdinaryMany):
    mode = Mode.X
    singular = Equations.singular


def equations_for(mode: Mode) -> type[Equations]:
    """Equations of a wave: those of `skymamba.raytrace.ray3d` for ISOTROPIC."""
    return {Mode.O: _Ordinary, Mode.X: _Extraordinary, Mode.ISOTROPIC: Equations}[Mode(mode)]


def _wave(mode: Mode) -> type[Equations]:
    if mode not in (Mode.O, Mode.X):
        raise InputError(f"mode must be Mode.O or Mode.X, got {mode!r}; isotropic rays are in skymamba.raytrace.ray3d")
    return equations_for(mode)


def trace(  # noqa: PLR0913 - every argument after the angles is a keyword
    medium: Medium,
    freq_hz: float,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    *,
    mode: Mode,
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
    """Trace a fan of O or X rays through an ionosphere that stands still at ``time_s``.

    The arguments not listed here are those of `skymamba.raytrace.ray3d.trace`.

    Parameters
    ----------
    medium
        The ionosphere. The density, its gradient and the magnetic field ``b_t`` are used.
    elevation_deg, azimuth_deg
        Direction of the wave normal at the transmitter. On the ground this is the direction of the ray as well.
    mode
        ``Mode.O`` or ``Mode.X`` (defined in `skymamba.physics.appleton_hartree`).

    Returns
    -------
    list of RayPath
        As from `skymamba.raytrace.ray3d.trace`. ``direction`` is the wave normal; the ray itself runs along the positions.
        ``meta["ray_normal_angle_deg"]`` is the angle between the two at every point, ``meta["refractive_index"]`` the index there, and
        ``meta["dispersion_error"]`` the largest ``|p^2 - n^2|``.

    Raises
    ------
    InputError
        Also for a medium without a magnetic field, and for the X wave where the gyrofrequency reaches the wave frequency.
    """
    source = Source(float(freq_hz), float(tx_lat_deg), float(tx_lon_deg), float(tx_alt_km), float(time_s))
    cfg = Settings.read(params, max_path_km=max_path_km, max_step_km=step_km, tol_km=tol)
    return trace_with(_wave(mode), medium, source, elevation_deg, azimuth_deg, cfg, stop_alt_km, params)


def trace_many(
    medium: Medium,
    freq_hz: npt.ArrayLike,
    elevation_deg: npt.ArrayLike,
    azimuth_deg: npt.ArrayLike,
    *,
    mode: Mode,
    tx_lat_deg: npt.ArrayLike,
    tx_lon_deg: npt.ArrayLike,
    tx_alt_km: float = 0.0,
    time_s: float = 0.0,
    stop_alt_km: float | None = None,
    max_ground_km: float | None = None,
    params: ParameterSet | None = None,
) -> list[RayPath]:
    """Trace O or X rays of several frequencies, from one place or each from its own: the next hops of many rays, for example.

    One call takes a fraction of the time of one call for each frequency or place.

    The arguments not listed here are those of `trace`.

    Parameters
    ----------
    freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg
        Wave frequency, direction of the wave normal, and transmitter. They broadcast; the rays come back in the flat order of the
        broadcast shape. Each ray is the one that `trace` gives, to rounding errors.
    max_ground_km
        End a ray (``MAX_LENGTH``) once it is this far from its transmitter, measured on the ground.

    Returns
    -------
    list of RayPath
        As from `trace`, with the same errors and warnings.
    """
    _wave(mode)
    if max_ground_km is not None and not max_ground_km > 0:
        raise InputError(f"max_ground_km must be positive, got {max_ground_km}")
    try:
        given = (freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg)
        f, el, az, lat, lon = (v.ravel() for v in np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in given)))
    except ValueError as e:
        raise InputError(f"freq_hz, elevation_deg, azimuth_deg and the transmitters do not broadcast: {e}") from e
    if not np.all(np.isfinite(f) & (f > 0)):
        raise InputError("freq_hz must be positive")
    if not f.size:
        return []
    places = zip(f.tolist(), lat.tolist(), lon.tolist(), strict=True)
    sources = [Source(*place, float(tx_alt_km), float(time_s)) for place in places]
    many: Callable[[Medium, Source, Settings], Equations]
    many = partial(_OrdinaryMany if Mode(mode) is Mode.O else _ExtraordinaryMany, freq_hz=f, sources=sources)
    rays = trace_with(many, medium, sources[0], el, az, Settings.read(params), stop_alt_km, params, max_ground_km)
    return [_from_its_own_place(ray, source) for ray, source in zip(rays, sources, strict=True)]


def _from_its_own_place(ray: RayPath, source: Source) -> RayPath:
    """The ray with longitudes within 180 degrees of its own transmitter, and with that transmitter in ``meta``."""
    if (ray.meta["tx_lat_deg"], ray.meta["tx_lon_deg"]) == (source.lat_deg, source.lon_deg):
        return ray
    turns = 360.0 * np.round((ray.lon_deg - source.lon_deg) / 360.0)
    place = {"tx_lat_deg": source.lat_deg, "tx_lon_deg": source.lon_deg}
    return replace(ray, lon_deg=ray.lon_deg - turns, meta={**ray.meta, **place})


def trace_one(medium: Medium, freq_hz: float, elevation_deg: float, azimuth_deg: float, **options: Any) -> RayPath:
    """Trace one ray; the options, ``mode`` among them, are those of `trace`."""
    rays = trace(medium, freq_hz, elevation_deg, azimuth_deg, **options)
    if len(rays) != 1:
        raise InputError(f"trace_one takes one elevation and one azimuth, got {len(rays)} rays")
    return rays[0]


__all__ = ["equations_for", "trace", "trace_many", "trace_one"]
