# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Absorption along a ray, traced without the magnetic field or as an O or X wave.

**What is integrated.** The loss along the ray, one way,

.. math:: A = 8.686\, \frac{\omega}{c} \int |\mathrm{Im}\, n|\, ds
            = 8.686\, \frac{\omega}{c} \int |\mathrm{Im}\, n|\, n_0\, dP' ,

with n the complex index of the mode at the angle between the wave normal and the field. An isotropic ray belongs to the index without
field and collisions, n0 = sqrt(1 - X), and a wave packet moves along it with ds = n0 dP', where P' is the group path. The group
path advances evenly at a turning point, where n0 can be zero: that is why P' is the variable. No point is left out and nothing
is divided by n0.

**At a turning point** this integral over real points is too small, because the wave with collisions turns at a complex point
(`skymamba.absorption.vertical`). What is right there is the first order in the collisions: the phase path changes by the
integral of the change of n^2, along the ray without collisions,

.. math:: A_1 = 8.686\, \frac{\omega}{2c} \int |\mathrm{Im}\, n^2|\, \frac{n_0}{n_{m}}\, dP' ,

with n_m the index of the mode without collisions (n_m = n0 without a field). It needs no complex points. For a constant nu and
no field A_1 is 8.686 nu / (2 c (1 + Z^2)) (P' - P), with P the phase path, in any layer and for any ray. ``total_db`` uses it
where n0^2 is below ``ray_absorption.turning_n2_low``, the first integral above ``turning_n2_high``, and a smooth mixture
between. The first integral is the better one away from turning points: it holds for any Z.
``meta["beyond_reflection_db"]`` is what this adds to the first integral.

**How good it is** (no field, against the complex phase integral on the sphere, ``tests/physics/test_absorption_turning.py``):
the error is below Z^2 + 1e-5 for elevations from 30 to 90 degrees at (f/fc)^2 = 0.5. It grows to 3.4 Z^2 for steep rays close
to the critical frequency, (f/fc)^2 = 0.9. The first integral alone is 2 % too small for Z = 1e-3 and 21 % for Z = 0.1 at
vertical incidence. First order is not good where Z is near 1 or more and X is above 0.2 at the same place.

**Rays of the O and X waves** (`skymamba.raytrace.magnetoionic`) have the loss of their own wave, on their own way. The energy does not
move along the wave normal there. Along the ray the phase path P grows by ``n_m cos(alpha) ds``, with alpha the angle between the two, and

.. math:: A = 8.686\, \frac{\omega}{c} \int \frac{|\mathrm{Im}\, n|}{n_m}\, dP , \qquad
          A_1 = 8.686\, \frac{\omega}{2c} \int \frac{|\mathrm{Im}\, n^2|}{n_m^2}\, dP ,

mixed as above, with ``n_m^2`` in the place of ``n0^2``. ``dP / (n_m^2 dP')`` is finite at a turning point; it comes from the equations of
the ray. Without a field these are the two integrals above. How good it is (``tests/physics/test_absorption_magnetoionic.py``):

- to first order in the collisions, 5e-6 of the loss, in a dipole field too;
- for more collisions the error is Z^2 for O and up to 15 Z^2 for X at 3 MHz, close to the gyrofrequency;
- against full waves at oblique incidence on layers of 5 km scale at 3 MHz: 0.1 %, and up to 0.6 % at some angles.

Where the O wave leaks into the Z mode, there is the warning or the NaN described below, with the leak for the direction of the ray. It is
largest where the wave normal comes to lie along the field at X = 1: there nothing of the O wave comes back. In layers of 2 or 3 km scale at
3 MHz a part of O becomes X, and of X becomes O, where the wave enters and leaves the layer. This is not in the ray value: it was up to
0.12 dB too low, and nothing warns of it.

**O and X on an isotropic ray** neglect that the two modes follow different paths:

- O and X are reflected at different heights, so the deviative part near the top of the ray is that of a wrong height. The
  non-deviative part, from the D and lower E region, needs only a small correction where X is small.
- The ray direction of a mode is not its wave normal. Here both are the direction of the isotropic ray.
- The O wave turns where the isotropic one does if the ray is vertical, and the result is that of `vertical_absorption` to first
  order in nu/nu_c, with nu_c the critical collision frequency. Where the field is steep it leaks into the Z mode; the same
  limits as there are applied to rays that turn close to X = 1, with an `AccuracyWarning`, and NaN from the turning point on.
- The X mode turns lower, at X = 1 - Y at vertical incidence. Where the isotropic ray goes higher than X can, there is no loss
  to give: the result is NaN from there on, with a `ValidityWarning`. Where the ray only just stays below, the first integral is
  used, an estimate of what it misses is in ``meta["turning_error_db"]``, and an `AccuracyWarning` is given if that matters.
  `skymamba.absorption.vertical` follows each mode to its own reflection.

**Between the points of the ray** the position is a cubic in the group path that fits the positions and the directions at both
ends, and the medium is asked at every point needed. So the result does not depend on where the tracer put its points, as long
as they resolve the path. Layers that the medium declares (`skymamba.contracts.ThinLayer`) are never stepped over.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple
from warnings import warn

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S, RE_KM
from ..contracts import AbsorptionResult, FloatArray, Medium, MediumState, Mode, RayPath, ThinLayer, thin_layers
from ..errors import AccuracyWarning, ConfigError, InputError, MissingInputError, ValidityWarning
from ..parameters import ParameterSet, default_parameters
from ..physics.appleton_hartree import refractive_index_squared
from ..raytrace import magnetoionic
from ..raytrace.ray3d import Settings, Source
from ..units import density_from_plasma_frequency_m3, gyrofrequency_hz, plasma_frequency_hz
from ._loss import Model, NeutralShare, Plasma, angle_to_field_deg, db_per_km_and_index, root
from ._quadrature import IntArray, Tolerance, integrate, positive
from ._turning import largest_leak_db, oblique_leak, window_transmission

_UNIT_TOL = 1e-6
_BENDING_X = 0.01  # a ray in thinner plasma is so straight that the distance between its points does not matter
_NEARLY_ONE = 1.0 - 1e-12  # largest X in a ratio of two indices that vanish together at X = 1
_LARGEST_SLANT = 100.0  # of Im(n^2)/Re(n^2), in the estimate for the X mode
_PANEL_PER_SCALE = 2.0  # 15 samples in a panel are never more than 0.14 of it apart


def _basis(lat_deg: FloatArray, lon_deg: FloatArray) -> FloatArray:
    """East, north and up as Cartesian unit vectors, ``S + (3, 3)``."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    sa, ca, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    rows = [[-so, co, np.zeros_like(so)], [-sa * co, -sa * so, ca], [ca * co, ca * so, sa]]
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


class _Segments(NamedTuple):
    """Ray between its points: position (km, Cartesian) and its rate of change with the group path, at both ends of each segment.

    The rate is n0 times the direction for an isotropic ray. For the index vector of an O or X ray the same cubics are used.
    """

    r: FloatArray
    p: FloatArray
    group_km: FloatArray
    lon_deg: FloatArray

    def at(self, segment: IntArray, done_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Position and its rate of change with the group path, ``done_km`` (segments, nodes) after the start of each segment."""
        h = self.group_km[segment][:, None, None]
        s = done_km[..., None] / h
        r0, r1 = self.r[segment][:, None], self.r[segment + 1][:, None]
        v0, v1 = h * self.p[segment][:, None], h * self.p[segment + 1][:, None]
        c2, c3 = 3.0 * (r1 - r0) - 2.0 * v0 - v1, v0 + v1 - 2.0 * (r1 - r0)
        return r0 + s * (v0 + s * (c2 + s * c3)), (v0 + s * (2.0 * c2 + 3.0 * s * c3)) / h

    def place(self, segment: IntArray, r: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Latitude, longitude (within 180 degrees of that of the ray) and height."""
        rho = np.hypot(r[..., 0], r[..., 1])
        lon, near = np.degrees(np.arctan2(r[..., 1], r[..., 0])), self.lon_deg[segment][:, None]
        lon = lon - 360.0 * np.round((lon - near) / 360.0)
        return np.degrees(np.arctan2(r[..., 2], rho)), lon, np.hypot(rho, r[..., 2]) - RE_KM


@dataclass
class _Loss:
    """Integrand over the panels of a ray, with a note of where the mode cannot follow it."""

    medium: Medium
    plasma: Plasma
    ray: RayPath
    path: _Segments
    time_s: float
    params: ParameterSet
    momentum: _Segments | None = None
    """Index times wave normal of an O or X ray; None for an isotropic ray."""
    cannot_follow: bool = False

    def __post_init__(self) -> None:
        self.deviative_n_max = self.params.number("absorption.deviative_n_max")
        self.min_n2 = self.params.number("ray_absorption.min_n2")
        self.low, self.high = (positive(self.params, f"ray_absorption.turning_n2_{x}") for x in ("low", "high"))
        if not self.high > self.low:
            raise ConfigError("ray_absorption.turning_n2_high must be above turning_n2_low")

    def __call__(self, segment: IntArray, done_km: FloatArray) -> FloatArray:
        """Rates per km of group path, in dB: loss, deviative loss, real-path loss, first-order loss, X-mode error; and the delay."""
        if self.momentum is not None:
            return self._own_wave(self.momentum, segment, done_km)
        r, p = self.path.at(segment, done_km)
        lat, lon, alt = self.path.place(segment, r)
        normal = np.einsum("...ij,...j->...i", _basis(lat, lon), p)
        state = self.medium.state(lat, lon, alt, self.time_s)
        x = np.asarray((plasma_frequency_hz(state.ne_m3) / self.ray.freq_hz) ** 2)
        n2 = self.plasma.index_squared(np.asarray(self.ray.freq_hz), state, normal, (lat, lon, alt))
        n, scale = root(n2), float(db_per_km_and_index(self.ray.freq_hz))
        loss = real = scale * -n.imag * np.linalg.norm(p, axis=-1)
        first, error = 0.5 * scale * -n2.imag, np.zeros(x.shape)
        if self.plasma.mode is Mode.X:
            # what is missed is the difference from first order, as if n_m = n0: 0.5 abs(Im n^2) = n0 abs(Im n) F
            slant = np.minimum(-n2.imag / np.maximum(n2.real, 1e-300), _LARGEST_SLANT)
            error = real * (np.sqrt(0.5 * (1.0 + np.hypot(1.0, slant))) - 1.0)
        else:
            away = self._away(1.0 - x)
            loss = away * real + (1.0 - away) * first * self._index_ratio(state, normal, x, away < 1)
        if self.plasma.mode is not Mode.ISOTROPIC:
            stopped = n2.real < self.min_n2
            self.cannot_follow |= bool(stopped.any())
            loss = np.where(stopped, np.nan, loss)
        return np.stack([loss, loss * (n.real < self.deviative_n_max), real, first, error, x], axis=-1)

    def _away(self, n2: FloatArray) -> FloatArray:
        """Weight of the full index: 0 near a turning point, 1 far from it."""
        u = np.clip((n2 - self.low) / (self.high - self.low), 0.0, 1.0)
        return np.asarray(u * u * (3.0 - 2.0 * u))

    def _own_wave(self, momentum: _Segments, segment: IntArray, done_km: FloatArray) -> FloatArray:
        """The same rates for an O or X ray and its own loss."""
        r, _ = self.path.at(segment, done_km)
        p, _ = momentum.at(segment, done_km)
        lat, lon, alt = self.path.place(segment, r)
        normal = np.einsum("...ij,...j->...i", _basis(lat, lon), p)
        state = self.medium.state(lat, lon, alt, self.time_s)
        x = np.asarray((plasma_frequency_hz(state.ne_m3) / self.ray.freq_hz) ** 2)
        n2 = self.plasma.index_squared(np.asarray(self.ray.freq_hz), state, normal, (lat, lon, alt))
        p2 = np.sum(normal * normal, axis=-1)
        phase = _phase_rate(self.plasma.mode, self.ray.freq_hz, x, state, normal)
        scale = float(db_per_km_and_index(self.ray.freq_hz))
        n = root(n2)
        real, first = scale * -n.imag * phase / np.sqrt(p2), 0.5 * scale * -n2.imag * phase / p2
        away = self._away(p2)
        loss = away * real + (1.0 - away) * first
        return np.stack([loss, loss * (n.real < self.deviative_n_max), real, first, np.zeros(x.shape), 1.0 - phase], axis=-1)

    def _index_ratio(self, state: MediumState, normal: FloatArray, x: FloatArray, where: npt.NDArray[np.bool_]) -> FloatArray:
        """n0 / n_m without collisions, at the points wanted; both vanish at X = 1."""
        out = np.ones(x.shape)
        if self.plasma.mode is Mode.ISOTROPIC or not where.any():
            return out
        b, theta = self.plasma.field(state, normal)
        x = np.minimum(x[where], _NEARLY_ONE)
        ne = x * density_from_plasma_frequency_m3(self.ray.freq_hz)
        n2 = refractive_index_squared(self.ray.freq_hz, ne, mode=self.plasma.mode, b_t=b[where], theta_deg=theta[where]).real
        out[where] = np.sqrt((1.0 - x) / n2)
        return out


def _phase_rate(mode: Mode, freq_hz: float, x: FloatArray, state: MediumState, normal: FloatArray) -> FloatArray:
    """Phase path for each km of group path of an O or X ray: the product of the index vector and the velocity."""
    y = np.nan_to_num(np.asarray(state.b_t)).reshape(-1, 3) * float(gyrofrequency_hz(1.0)) / freq_hz
    p, flat = normal.reshape(-1, 3), x.ravel()
    h = magnetoionic.hamiltonian(mode, flat, y, p)
    return np.reshape(np.sum(p * h.p, axis=1) * magnetoionic.per_group(h, flat, y, p), x.shape)


def _index_on_ray(medium: Medium, ray: RayPath, n: int, time_s: float) -> FloatArray:
    """Index without collisions at the points of an O or X ray: that of the tracer, or from the medium if the ray does not have it."""
    known = np.asarray(ray.meta.get("refractive_index", np.empty(0)), dtype=float)
    if known.shape == ray.alt_km.shape:
        return known[:n]
    state = medium.state(ray.lat_deg[:n], ray.lon_deg[:n], ray.alt_km[:n], time_s)
    b_t = np.nan_to_num(np.asarray(state.b_t))
    strength = np.linalg.norm(b_t, axis=-1)
    x = (plasma_frequency_hz(state.ne_m3) / ray.freq_hz) ** 2
    turns = 1.0 - gyrofrequency_hz(strength) / ray.freq_hz if ray.mode is Mode.X else np.ones(n)
    n2 = refractive_index_squared(
        ray.freq_hz, state.ne_m3, mode=ray.mode, b_t=strength, theta_deg=angle_to_field_deg(ray.direction[:n], b_t)
    ).real
    return np.sqrt(np.where(x < turns, np.maximum(n2, 0.0), 0.0))


def _own_path(
    medium: Medium, ray: RayPath, n: int, time_s: float, params: ParameterSet
) -> tuple[_Segments, _Segments, FloatArray]:
    """An O or X ray between its points, its index vector there, and its index at the points."""
    if medium.state(ray.lat_deg[:1], ray.lon_deg[:1], ray.alt_km[:1], time_s).b_t is None:
        raise MissingInputError(f"the {ray.mode} mode needs the magnetic field, and the medium has none (b_t)")
    source = Source(ray.freq_hz, float(ray.lat_deg[0]), float(ray.lon_deg[0]), 0.0, time_s)
    equations = magnetoionic.equations_for(ray.mode)(medium, source, Settings.read(params))
    index, basis = _index_on_ray(medium, ray, n, time_s), _basis(ray.lat_deg[:n], ray.lon_deg[:n])
    y = np.zeros((n, equations.n_state))
    y[:, :3] = (RE_KM + ray.alt_km[:n, None]) * basis[:, 2]
    y[:, 3:6] = index[:, None] * np.einsum("nij,ni->nj", basis, ray.direction[:n])
    rate = equations(y)
    group, lon = np.diff(ray.group_path_km[:n]), ray.lon_deg[:n]
    return _Segments(y[:, :3], rate[:, :3], group, lon), _Segments(y[:, 3:6], rate[:, 3:6], group, lon), index


def _first_part(good: npt.NDArray[np.bool_]) -> int:
    """How many points come before the first bad one."""
    return int(good.size if good.all() else np.argmin(good))


def _usable(medium: Medium, ray: RayPath, time_s: float) -> tuple[int, FloatArray]:
    """Number of points from the start that are finite and inside the medium, and X there."""
    places = np.column_stack([ray.lat_deg, ray.lon_deg, ray.alt_km, ray.group_path_km, ray.ray_length_km, ray.direction])
    finite = _first_part(np.isfinite(places).all(axis=1))
    ne = medium.state(ray.lat_deg[:finite], ray.lon_deg[:finite], ray.alt_km[:finite], time_s).ne_m3
    n = _first_part(np.isfinite(ne))
    if n == 0:
        raise InputError("the ray starts outside the medium, or its first point is not finite")
    if np.isfinite(ne[n:]).any():
        raise InputError(f"the ray leaves the medium at point {n} and comes back: it was not traced in this medium")
    if finite - n > 1:
        warn(
            f"the last {finite - n} points of the ray are outside the medium: no absorption there", ValidityWarning, stacklevel=3
        )
    if (np.diff(ray.group_path_km[:n]) < 0).any():
        raise InputError("the group path of the ray must not decrease")
    if (np.abs(np.linalg.norm(ray.direction[:n], axis=1) - 1.0) > _UNIT_TOL).any():
        raise InputError("the directions of the ray must be unit vectors")
    return n, np.asarray((plasma_frequency_hz(ne[:n]) / ray.freq_hz) ** 2)


def _check_shape(path: _Segments, n0: FloatArray, params: ParameterSet) -> None:
    """Refuse directions that point backwards, and warn where the points are too far apart to know the path between them."""
    step = np.diff(path.r, axis=0)
    first, last = (np.einsum("ij,ij->i", step, p) for p in (path.p[:-1], path.p[1:]))
    if ((first < 0) & (last < 0)).any():
        raise InputError(
            "the directions of the ray point against its path: they must be those of the wave, from the transmitter on"
        )
    in_plasma = np.minimum(n0[:-1], n0[1:]) ** 2 < 1.0 - _BENDING_X
    far = float(np.max(path.group_km[in_plasma], initial=0.0))
    if far > positive(params, "ray_absorption.max_spacing_km"):
        warn(
            f"points of the ray inside the plasma are {far:.0f} km apart: the path between them is a guess",
            AccuracyWarning,
            stacklevel=3,
        )


Panels = tuple[FloatArray, FloatArray, IntArray]


def _cut(panels: Panels, count: IntArray) -> Panels:
    """Cut each panel into ``count`` equal parts (0 drops it)."""
    lo, hi, segment = panels
    part = np.repeat(np.arange(count.size), count)
    k = np.arange(part.size) - np.repeat(np.cumsum(count) - count, count)
    width = (hi - lo)[part] / count[part]
    return lo[part] + k * width, lo[part] + (k + 1) * width, segment[part]


def _thin(panels: Panels, path: _Segments, layers: Sequence[ThinLayer]) -> Panels:
    """Cut the panels that touch a thin layer so that they do not jump over it, in height or along the ground."""
    for layer in layers:
        lo, hi, segment = panels
        r, p = path.at(segment, np.stack([lo, hi], axis=1))
        alt = np.linalg.norm(r, axis=-1) - RE_KM
        up = np.abs(np.sum(p * r, axis=-1)) / np.linalg.norm(r, axis=-1)
        climb = np.maximum(np.abs(alt[:, 1] - alt[:, 0]), 0.5 * up.sum(axis=1) * (hi - lo))  # the second: a turning point inside
        touches = (alt.min(axis=1) - climb < layer.top_km) & (alt.max(axis=1) + climb > layer.bottom_km)
        along = np.sqrt(np.maximum(np.sum((r[:, 1] - r[:, 0]) ** 2, axis=-1) - (alt[:, 1] - alt[:, 0]) ** 2, 0.0))
        parts = np.maximum(climb / layer.scale_km, along / layer.horizontal_scale_km) / _PANEL_PER_SCALE
        panels = _cut(panels, np.where(touches, np.maximum(np.ceil(parts), 1), 1).astype(np.int64))
    return panels


def _panels(alt_km: FloatArray, path: _Segments, medium: Medium, params: ParameterSet) -> Panels:
    """Cut the segments so that no panel climbs or goes further than allowed."""
    climb, step = (positive(params, f"ray_absorption.{n}") for n in ("max_height_step_km", "max_step_km"))
    count = np.ceil(np.maximum(np.abs(np.diff(alt_km)) / climb, path.group_km / step)).astype(np.int64)
    count[path.group_km == 0] = 0
    whole = np.zeros(count.size), path.group_km, np.arange(count.size)
    return _thin(_cut(whole, count), path, thin_layers(medium))


def _leaks_from(loss: _Loss, index: FloatArray, x: FloatArray) -> int | None:
    """Point from which on the O wave is lost to the Z mode, if there is one; a warning for a small loss."""
    ray, top = loss.ray, int(np.argmin(np.maximum(1.0 - x, 0.0)))
    if loss.plasma.mode is not Mode.O or 1.0 - x[top] > loss.low:
        return None
    s = loss.medium.state(ray.lat_deg[top : top + 1], ray.lon_deg[top : top + 1], ray.alt_km[top : top + 1], loss.time_s)
    b, _ = loss.plasma.field(s, s.grad_ne_m3_km)  # refuses a medium without a field
    slope = np.linalg.norm(s.grad_ne_m3_km, axis=-1)
    with np.errstate(divide="ignore"):
        phase = 2.0 * np.pi * ray.freq_hz / C_KM_S * density_from_plasma_frequency_m3(ray.freq_hz) / slope
    b_t = np.zeros(3) if s.b_t is None else s.b_t
    if loss.momentum is None:
        part = float(window_transmission(gyrofrequency_hz(b) / ray.freq_hz, angle_to_field_deg(s.grad_ne_m3_km, b_t), phase)[0])
    elif slope[0] > 0:
        up = s.grad_ne_m3_km[0] / slope[0]
        y = np.asarray(b_t).reshape(3) * float(gyrofrequency_hz(1.0)) / ray.freq_hz
        part = oblique_leak(y, up, index[top] * ray.direction[top], float(phase[0]))
    else:
        part = 0.0
    warn_at, most = (positive(loss.params, f"turning_point.{n}") for n in ("warn_transmission", "max_transmission"))
    if part > most:
        warn(
            "the field is so steep that much of the O wave goes into the Z mode: no absorption after that",
            AccuracyWarning,
            stacklevel=3,
        )
        return top
    if part > warn_at:
        lost = largest_leak_db(part)
        text = (
            f"the field is steep: the O wave leaks into the Z mode, and is weaker by up to {lost:.2g} dB after its turning point"
        )
        warn(text, AccuracyWarning, stacklevel=3)
    return None


def _checked(ray: RayPath, loss: _Loss, sums: FloatArray, n: int, params: ParameterSet) -> None:
    """Refuse or warn where the ray and the medium do not belong together."""
    if loss.cannot_follow:
        warn(
            f"the {loss.plasma.mode} wave cannot follow this ray to its top: absorption is NaN from there on",
            ValidityWarning,
            stacklevel=3,
        )
    elif np.isnan(sums).any():
        raise InputError("the medium has no density or no collision frequency between two points of the ray")
    group, phase = (float(v[n - 1] - v[0]) for v in (ray.group_path_km, ray.phase_path_km))
    delay, given = float(sums[:, 5].sum()), group - phase
    part, floor = (positive(params, f"ray_absorption.{x}") for x in ("max_delay_error", "min_delay"))
    if abs(delay - given) > part * given + floor * group:
        text = f"group minus phase path is {given:.4g} km in the ray and {delay:.4g} km in this medium: "
        text += "the ray was traced in another medium, or has too few points"
        warn(text, ValidityWarning, stacklevel=3)
    if sums[:, 4].sum() > positive(params, "ray_absorption.max_turning_error") * sums[:, 0].sum():
        warn(
            "the X wave almost turns on this ray: the loss there is too small (meta['turning_error_db'])",
            AccuracyWarning,
            stacklevel=3,
        )


def absorption_along_ray(
    medium: Medium,
    ray: RayPath,
    *,
    mode: Mode | None = None,
    model: Model = "appleton_hartree",
    neutral_share: NeutralShare | None = None,
    time_s: float | None = None,
    params: ParameterSet | None = None,
) -> AbsorptionResult:
    """Absorption along a ray, from its first point to its last.

    Parameters
    ----------
    medium
        The ionosphere in which the ray was traced, with ``nu_hz`` (momentum transfer) and, for O and X, ``b_t``.
    ray
        An isotropic ray, or one of the O or the X wave. If it ends in NaN, or leaves the medium, the absorption up to the last good
        point is returned, and ``cumulative_db`` is NaN after it.
    mode
        Mode whose loss is wanted (None: that of the ray). An O or X ray has the loss of its own wave only. The module says what O and X
        on an isotropic ray neglect.
    model
        ``"appleton_hartree"`` or ``"sen_wyller"``. The second is the better one in the D region.
    neutral_share
        For Sen-Wyller: which part of ``nu_hz`` is with neutrals, 0 to 1 (None: ``absorption.neutral_share``, all of it).
    time_s
        Time given to the medium (None: ``ray.meta["time_s"]``, or 0).
    params
        Settings (None: the shipped ones).

    Returns
    -------
    AbsorptionResult
        Positive dB, one way, the turning point included. ``meta`` has ``beyond_reflection_db`` (the part of the total that
        the integral of abs(Im n) over the length of the ray does not have), ``first_order_db`` (not for O and X on an
        isotropic ray), ``turning_error_db`` (X on an isotropic ray: what the total may miss), ``deviative_n_max`` and ``points_used``.
    """
    par = params or default_parameters()
    plasma = Plasma.checked(ray.mode if mode is None else mode, model, neutral_share, par)
    if ray.mode is not Mode.ISOTROPIC and plasma.mode is not ray.mode:
        raise InputError(
            f"the ray was traced for the {ray.mode} mode, and has the loss of that wave only; got mode {plasma.mode}"
        )
    time = float(ray.meta.get("time_s", 0.0)) if time_s is None else time_s
    n, x = _usable(medium, ray, time)
    momentum = None
    if ray.mode is Mode.ISOTROPIC:
        n0, basis = np.sqrt(np.maximum(1.0 - x, 0.0)), _basis(ray.lat_deg[:n], ray.lon_deg[:n])
        path = _Segments(
            (RE_KM + ray.alt_km[:n, None]) * basis[:, 2],
            n0[:, None] * np.einsum("nij,ni->nj", basis, ray.direction[:n]),
            np.diff(ray.group_path_km[:n]),
            ray.lon_deg[:n],
        )
    else:
        path, momentum, n0 = _own_path(medium, ray, n, time, par)
    _check_shape(path, n0, par)
    loss = _Loss(medium, plasma, ray, path, time, par, momentum)
    lo, hi, segment = _panels(ray.alt_km[:n], path, medium, par)
    one = np.zeros(segment.size, dtype=np.int64)
    sums, converged = integrate(lambda x, i: loss(segment[i], x), lo, hi, one, Tolerance.read(par), checked=2)
    _checked(ray, loss, sums, n, par)
    if not converged:
        warn("the absorption integral did not reach absorption.rel_tol", AccuracyWarning, stacklevel=2)
    cumulative = np.full(ray.alt_km.size, np.nan)
    cumulative[:n] = np.concatenate([[0.0], np.cumsum(np.bincount(segment, sums[:, 0], n - 1))])
    if (lost := _leaks_from(loss, n0, x)) is not None:
        cumulative[lost:] = np.nan
    total = float(cumulative[n - 1])
    parts = sums.sum(axis=0)
    deviative = float(parts[1]) if np.isfinite(total) else np.nan
    meta = {
        "mode": plasma.mode,
        "model": model,
        "deviative_n_max": loss.deviative_n_max,
        "points_used": n,
        "time_s": time,
        "parameters": par.fingerprint(),
        "beyond_reflection_db": float(parts[0] - parts[2]),
    }
    if momentum is not None or plasma.mode is Mode.ISOTROPIC:
        meta["first_order_db"] = float(parts[3])
    if momentum is None and plasma.mode is Mode.X:
        meta["turning_error_db"] = float(parts[4])
    return AbsorptionResult(total, cumulative, deviative, total - deviative, meta)


__all__ = ["absorption_along_ray"]
