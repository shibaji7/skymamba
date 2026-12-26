# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Vertical sounding: reflection heights, virtual heights and ionograms.

The wave goes straight up. The virtual height is half the group path of the echo,

.. math:: h'(f) = \int_0^{h_r} n'(f, h)\, dh, \qquad n' = n + f\, \partial n / \partial f,

with ``n'`` from `skymamba.physics.appleton_hartree`, the field of the medium and the angle between the field and the vertical (Budden
1985, The Propagation of Radio Waves, chapter 13; Davies 1990, Ionospheric Radio, chapter 5).

**Where the wave turns** (without collisions; X = (fp/f)^2, Y = fB/f, both at the reflection height):

============================  =====================================  ==================================================
Mode                          Condition                              Cutoff frequency
============================  =====================================  ==================================================
ISOTROPIC, O                  X = 1                                  fp
X, f above fB                 X = 1 - Y                              fx = sqrt(fp^2 + fB^2/4) + fB/2
X, f at or below fB           X = 1 + Y                              fz = sqrt(fp^2 + fB^2/4) - fB/2
O, field exactly vertical     X = 1 + Y                              fz
X, same field, f below fB     none: it is the whistler               none
============================  =====================================  ==================================================

- Below the gyrofrequency the X = 1 - Y level does not exist. The wave called X (see the labels in `appleton_hartree`) has n > 1 up to
  X = 1 and turns only at X = 1 + Y, above the O wave. Collisions, which matter at such low frequencies, are not in this picture.
- fB decreases with height. If f lies between two values of fB(h), the X wave meets f = fB(h), the cyclotron resonance (below).
- The lowest level where the condition holds is the reflection. It is bracketed between scanned heights, to which the peak of every layer is
  added, and then found by bisection on the medium itself.
- The scan looks every ``vertical.scan_step_km``, and closer in the thin layers that the medium declares (`skymamba.contracts.thin_layers`).
  A thinner layer that is not declared can be missed.

**Collisions are ignored**, also in the delay. The index is then zero at a complex height, and the real part of the integral up to it
differs only in second order in nu/omega: at 3 MHz in a Chapman layer (foF2 8 MHz, scale height 50 km, no field) by -1e-4 km for
nu = 1e5 s^-1 and by -0.01 km for 1e6 s^-1. The O mode is an exception where nu comes near the coupling value nu_c (see
`appleton_hartree`), that is with a field close to the vertical or at low frequencies: the wave then partly passes X = 1.

**The cyclotron resonance.** Near f = fB(h) the X wave has ``n^2 = 1 - beta/s`` at the height s above it, where
``beta = X L (1 + cos^2)/2``, L = abs(fB/(dfB/dh)) and the angle is that between the field and the vertical (from the Appleton equation
for X << 1). The share ``exp(-pi k beta)`` of the power passes, k = 2 pi f/c (Budden 1985, chapter 19); the rest is absorbed. If the
share is above ``vertical.min_passed_share``, the wave goes on. Otherwise there is no echo and the status is ``FAILED``. The phase path
of the wave that passes is the principal value of the integral of n, and h' = d(f P)/df then the finite part of the integral of n': next to
the resonance n' = 1 + beta L/(2 s^2), so that the heights within w on both sides together count ``2 w - beta L/w``. The first term is a
group index of 1; the second cancels what the integral outside gains as w becomes smaller. The rest is of the order beta L w/H^2, with H the
scale height of the density there. w is ``vertical.resonance_half_width_km``.

**The coupling zone.** The O wave, and the X wave below fB, change quickly where abs(1 - X) is about Y sin^2/(2 cos), with the angle between
the field and the vertical. However narrow this zone is, it adds a finite delay. The cells of the integration are cut to its width; if it
is narrower than ``vertical.min_coupling_width``, its limit is used instead. That limit follows from h' = d(f P)/df with the phase path P,
the integral of n: where n jumps from n1 to n2 at X = 1, the delay is 2 (n1 - n2)/abs(dX/dh).

The integral uses ``h = hr - t^2``, which removes the 1/n singularity, and halves its cells until each is accurate.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.special import cosdg, sindg

from ..constants import C_KM_S
from ..contracts import FloatArray, Medium, Mode, RayStatus, thin_layers
from ..errors import ConfigError, ConvergenceError, InputError, MissingInputError
from ..ionosphere.structures.sporadic_e import SlopingLayer
from ..parameters import ParameterSet, default_parameters
from ..physics.appleton_hartree import group_index, refractive_index
from ..units import density_from_plasma_frequency_m3, gyrofrequency_hz, plasma_frequency_hz

IntArray = npt.NDArray[np.int64]

# Gauss-Kronrod pair with 7 and 15 points on [-1, 1] (QUADPACK, Piessens et al. 1983, routine QK15): positive nodes, largest first
_GK_X = [0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926]
_GK_X += [0.741531185599394439863864773280788, 0.586087235467691130294144691258573, 0.405845151377397166906606412076961]
_GK_X += [0.207784955007898467600689403773245, 0.0]
_GK_K = [0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518]
_GK_K += [0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014]
_GK_K += [0.204432940075298892414161999234649, 0.209482141084727828012999174891714]
_GK_G = [0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0]
_GK_G += [0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327]
_NODES = np.array([-x for x in _GK_X] + _GK_X[-2::-1])
HALF_TURN_DEG = 180.0
_ROUNDING = 1e-15
_CLOSE_X, _CLOSE_KM = 1e-6, 1e-3  # there 1 - X comes from the slope and the bend of the layer
_BELOW_KM = 1e-4  # distance over which the bend is measured
_PROMINENCE = 1e-12  # of a peak, relative to the highest cutoff frequency; rounding makes peaks of a few 1e-16
_KRONROD, _GAUSS = (np.array(w + w[-2::-1]) for w in (_GK_K, _GK_G))


@dataclass(frozen=True)
class Settings:
    """Settings of the sounding; ``defaults/raytrace2d.toml`` explains each."""

    scan_step_km: float
    scan_top_km: float
    panel_km: float
    tol_km: float
    max_cells: float
    min_coupling_width: float
    min_passed_share: float
    resonance_half_width_km: float

    @classmethod
    def read(cls, params: ParameterSet | None, **arguments: float | None) -> Settings:
        """Take the values from ``params`` (None: the shipped ones); arguments that are not None win."""
        p = default_parameters() if params is None else params
        values = {}
        for name in (f.name for f in fields(cls)):
            given = arguments.get(name)
            values[name] = p.number(f"vertical.{name}") if given is None else float(given)
            if not (np.isfinite(values[name]) and values[name] > 0):
                raise ConfigError(f"vertical.{name} must be positive, got {values[name]}")
        if values["min_passed_share"] >= 1:
            raise ConfigError(f"vertical.min_passed_share must be below 1, got {values['min_passed_share']}")
        return cls(**values)


@dataclass(frozen=True)
class Ionogram:
    """Echoes of a vertical sounding; the arrays have the shape (modes, frequencies)."""

    freqs_hz: FloatArray
    modes: tuple[Mode, ...]
    virtual_height_km: FloatArray
    """Half the group path of the echo; NaN without an echo."""
    reflection_height_km: FloatArray
    """True height of reflection; NaN without an echo."""
    status: npt.NDArray[np.object_]
    """`RayStatus`: ``REFLECTED``, ``PENETRATED``, ``LEFT_GRID`` (site or time outside the medium) or ``FAILED`` (cyclotron resonance)."""
    meta: dict[str, Any] = field(default_factory=dict)


class LayerPeaks(NamedTuple):
    """Peaks of the layers that a sounder on the ground can see: each has a higher critical frequency than everything below it."""

    alt_km: FloatArray
    critical_hz: FloatArray


class _Plasma(NamedTuple):
    ne_m3: FloatArray
    b_t: FloatArray
    theta_deg: FloatArray


class _Levels(NamedTuple):
    """Cutoff frequencies of one mode."""

    cutoff_hz: FloatArray
    below_fb_hz: FloatArray
    """Cutoff that holds instead where the wave frequency is at or below ``fb_hz``."""
    fb_hz: FloatArray
    """Gyrofrequency for the X mode; zero for the others, which do not care."""
    fp_hz: FloatArray

    def margin_hz(self, freqs_hz: FloatArray | float) -> FloatArray:
        """How far the frequencies are above the cutoff: positive where the wave propagates."""
        return np.asarray(freqs_hz - np.where(self.fb_hz >= freqs_hz, self.below_fb_hz, self.cutoff_hz))


class _Column:
    """The medium above one site, seen by one mode."""

    def __init__(self, medium: Medium, mode: Mode, site: tuple[float, float, float], cfg: Settings) -> None:
        if not isinstance(medium, Medium):
            raise InputError(f"medium must be a Medium, got {type(medium).__name__}")
        self.medium, self.mode, self.site, self.cfg = medium, Mode(mode), site, cfg
        self.fine = _inside_thin_layers(medium, site)
        alt = np.union1d(np.arange(0.0, cfg.scan_top_km + cfg.scan_step_km, cfg.scan_step_km), self.fine)
        inside = np.isfinite(self.plasma(alt).ne_m3)
        self.scan = alt if inside.all() else alt[: int(np.argmin(inside))]
        self.peaks = np.unique(np.concatenate([self.find_peaks(i) for i in (0, 1)]))
        self.nodes = np.union1d(self.scan, self.peaks)

    def plasma(self, alt_km: FloatArray) -> _Plasma:
        """Density, field strength and angle of the field to the vertical."""
        lat, lon, time_s = self.site
        m = self.medium.state(lat, lon, alt_km, time_s)
        if self.mode is Mode.ISOTROPIC:
            return _Plasma(m.ne_m3, np.zeros_like(alt_km), np.zeros_like(alt_km))
        if m.b_t is None:
            raise MissingInputError(f"mode {self.mode} needs the magnetic field, and the medium has none")
        level = np.hypot(m.b_t[..., 0], m.b_t[..., 1])
        broken = np.isfinite(m.ne_m3) & ~np.isfinite(m.b_t).all(axis=-1)
        if broken.any():
            raise InputError(
                f"the magnetic field is not finite at {float(alt_km[broken][0]):g} km, where the medium has a density"
            )
        return _Plasma(m.ne_m3, np.hypot(level, m.b_t[..., 2]), np.degrees(np.arctan2(level, m.b_t[..., 2])))

    def levels(self, alt_km: FloatArray) -> _Levels:
        """The frequencies that decide where the wave propagates, at these heights."""
        p = self.plasma(alt_km)
        fp, fb = plasma_frequency_hz(p.ne_m3), gyrofrequency_hz(p.b_t)
        fz = np.where(fp == 0, 0.0, fp**2 / np.where(fp == 0, 1.0, np.sqrt(fp**2 + 0.25 * fb**2) + 0.5 * fb))
        along = (p.theta_deg == 0) | (p.theta_deg == HALF_TURN_DEG)
        if self.mode is Mode.X:
            return _Levels(fz + fb, np.where(along, 0.0, fz), fb, fp)
        return _Levels(np.where(along, fz, fp) if self.mode is Mode.O else fp, fz, np.zeros_like(fb), fp)

    @functools.cached_property
    def _at_nodes(self) -> _Levels:
        return self.levels(self.nodes)

    def find_peaks(self, which: int) -> FloatArray:
        """Heights of the local maxima of a cutoff frequency (0: the usual one, 1: the one below fB), all narrowed down together."""
        v = self.levels(self.scan)[which]
        found = find_peaks(v, prominence=_PROMINENCE * float(np.max(v, initial=0.0)))[0]
        at, half = self.scan[found], np.maximum(np.diff(self.scan)[found - 1], np.diff(self.scan)[found])
        parts = np.linspace(-1.0, 1.0, 9)
        for _ in range(16 if at.size else 0):  # 0.1 km becomes 2e-11 km
            trial = at[:, None] + half[:, None] * parts
            value = self.levels(trial)[which]
            at = trial[np.arange(at.size), np.argmax(np.where(np.isfinite(value), value, -np.inf), axis=1)]
            half = 0.25 * half
        return np.asarray(at)

    def reflect(self, freqs_hz: FloatArray) -> tuple[FloatArray, npt.NDArray[np.object_]]:
        """Reflection height (the last point where the wave still propagates) and status of each frequency."""
        height = np.full(freqs_hz.shape, np.nan)
        if not self.scan.size:
            return height, np.array([RayStatus.LEFT_GRID] * freqs_hz.size, dtype=object)
        if (self._at_nodes.margin_hz(freqs_hz[:, None])[:, 0] <= 0).any():
            raise InputError("no wave leaves the ground: the plasma there is too dense for the frequency")
        found = [self._stop(f) for f in freqs_hz.tolist()]
        status = np.array([s for s, _, _ in found], dtype=object)
        lo, hi = (np.array([b[i] for b in found], dtype=float) for i in (1, 2))
        hit = np.isfinite(lo)
        height[hit] = self._bisect(freqs_hz[hit], lo[hit], hi[hit])
        return height, status

    def _stop(self, freq_hz: float) -> tuple[RayStatus, float, float]:
        """How the wave ends, and the heights between which it is reflected (NaN if it is not)."""
        stops, lowest = self._at_nodes.margin_hz(freq_hz) <= 0, 0.0
        for r in self.resonances(freq_hz):
            if _first(stops) < np.searchsorted(self.nodes, r.alt_km):
                break
            if not r.passed:
                return RayStatus.FAILED, np.nan, np.nan
            lowest = r.alt_km + r.half_width_km
            stops &= self.nodes > lowest  # just above the resonance the wave tunnels through a layer X L thick
        i = _first(stops)
        if i == self.nodes.size:
            return RayStatus.PENETRATED, np.nan, np.nan
        return RayStatus.REFLECTED, max(float(self.nodes[i - 1]), lowest), float(self.nodes[i])

    def resonances(self, freq_hz: float) -> list[_Resonance]:
        """Where the gyrofrequency falls to the wave frequency, for the X wave, from the ground up."""
        above = self._at_nodes.fb_hz >= freq_hz
        return [self._resonance(freq_hz, int(i)) for i in np.flatnonzero(above[:-1] & ~above[1:])]

    def _resonance(self, freq_hz: float, node: int) -> _Resonance:
        """The resonance between a node and the next one."""
        at = brentq(lambda h: float(self.levels(np.array(h)).fb_hz) - freq_hz, *self.nodes[node : node + 2], xtol=1e-12)
        w = self.cfg.resonance_half_width_km
        alt = np.array([max(at - w, 0.0), at, min(at + w, self.nodes[-1])])
        around = self.levels(alt)
        length = freq_hz * (alt[2] - alt[0]) / max(float(around.fb_hz[0] - around.fb_hz[2]), 1e-300)
        cos2 = float(cosdg(self.plasma(np.array(at)).theta_deg)) ** 2
        beta = 0.5 * length * (around.fp_hz / freq_hz) ** 2 * (1.0 + cos2)
        # with the highest density of the three, for the edge of a layer
        share = np.exp(-np.pi * 2.0 * np.pi * freq_hz / C_KM_S * np.max(beta))
        passed = share > self.cfg.min_passed_share and around.margin_hz(freq_hz)[2] > 0
        # the same width on both sides, also next to the ground
        return _Resonance(at, float(min(at - alt[0], alt[2] - at)), float(beta[1]) * length, bool(passed))

    def _bisect(self, freqs_hz: FloatArray, lo: FloatArray, hi: FloatArray) -> FloatArray:
        """Highest number in each bracket where the wave still propagates."""
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if not np.any((mid > lo) & (mid < hi)):
                break
            free = self.levels(mid).margin_hz(freqs_hz) > 0
            lo, hi = np.where(free, mid, lo), np.where(free, hi, mid)
        return lo

    def zones(self, freq_hz: float, top_km: float) -> list[_Zone]:
        """Coupling zones, at X = 1, that a wave reflected at ``top_km`` meets."""
        if self.mode is Mode.ISOTROPIC:
            return []
        fp = self._at_nodes.fp_hz
        below = np.flatnonzero((self.nodes[1:] <= top_km) & ((fp[:-1] < freq_hz) != (fp[1:] < freq_hz)))
        found = [self._zone(freq_hz, brentq(self._to_plasma_level, *self.nodes[i : i + 2], (freq_hz,), 1e-13)) for i in below]
        if self.mode is Mode.O:  # reflected at X = 1, but for a field that is exactly vertical
            found.append(self._zone(freq_hz, top_km))
        return [z for z in found if z.width > 0]

    def _to_plasma_level(self, alt_km: float, freq_hz: float) -> float:
        return float(plasma_frequency_hz(self.plasma(np.array(alt_km)).ne_m3)) - freq_hz

    def _zone(self, freq_hz: float, alt_km: float) -> _Zone:
        lat, lon, time_s = self.site
        at = np.array([alt_km, alt_km - _BELOW_KM])
        slope = self.medium.state(lat, lon, at, time_s).grad_ne_m3_km[..., 2] * float(plasma_frequency_hz(1.0)) ** 2 / freq_hz**2
        width = float(_coupling_width(freq_hz, self.plasma(at[:1]))[0])
        return _Zone(alt_km, width, abs(float(slope[0])), float(slope[1] - slope[0]) / (2.0 * _BELOW_KM))


class _Zone(NamedTuple):
    """Heights around X = 1 where the index follows the angle of the field."""

    alt_km: float
    width: float
    """In X."""
    slope_km: float
    """dX/dh, per km, positive."""
    bend_km2: float
    """Half of the second derivative with the sign changed, for ``1 - X = slope s + bend s^2`` at ``s`` below a reflection."""


class _Resonance(NamedTuple):
    """Neighbourhood of the height where the wave frequency is the gyrofrequency."""

    alt_km: float
    half_width_km: float
    strength_km2: float
    """beta L (see the top of this module)."""
    passed: bool

    def delay_km(self) -> float:
        """Finite part of the integral of the group index over the neighbourhood."""
        w = self.half_width_km
        return 2.0 * w - self.strength_km2 / w if w > 0 else 0.0


def _coupling_width(freq_hz: FloatArray | float, p: _Plasma) -> FloatArray:
    """Y sin^2/(2 cos): the collisionless coupling value Zc of `appleton_hartree`."""
    return np.asarray(
        gyrofrequency_hz(p.b_t) / freq_hz * sindg(p.theta_deg) ** 2 / np.maximum(2.0 * np.abs(cosdg(p.theta_deg)), 1e-100)
    )


def _first(flags: npt.NDArray[np.bool_]) -> int:
    """Index of the first True, or the size if there is none."""
    return int(np.argmax(flags)) if flags.any() else flags.size


def _inside_thin_layers(medium: Medium, site: tuple[float, float, float]) -> FloatArray:
    """Heights that divide every declared thin layer into steps of at most a quarter of its scale; a tilted one where it is at the site."""
    lat, lon, time_s = site
    parts = [np.zeros(0)]
    for t in thin_layers(medium):
        bottom, top = t.bottom_km, t.top_km
        if isinstance(t, SlopingLayer):
            bottom, top = (float(v) for v in t.above(np.asarray(lat), np.asarray(lon), time_s)[:2])
        n = int(np.ceil((top - bottom) / (0.25 * t.scale_km)))
        parts.append(np.linspace(bottom, top, n + 1))
    alt = np.concatenate(parts)
    return alt[alt >= 0.0]


def _group_index(column: _Column, freqs_hz: FloatArray, alt_km: FloatArray, near: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Group index without collisions, and the distance of X below its value at the reflection.

    Where ``near`` is positive (`_near_reflection`) it is that distance for the O wave, better known than from the height. The density is
    then taken from it, and what is left of the rounding of X is removed with n' proportional to its inverse root. Where the coupling zone
    is too narrow for the numbers, the index is that of a vertical field.
    """
    p = column.plasma(alt_km)
    ne = np.where(near > 0, density_from_plasma_frequency_m3(freqs_hz) * (1.0 - near), p.ne_m3)
    x, y = (plasma_frequency_hz(ne) / freqs_hz) ** 2, gyrofrequency_hz(p.b_t) / freqs_hz
    narrow = _coupling_width(freqs_hz, p) < column.cfg.min_coupling_width
    along = (p.theta_deg == 0) | (p.theta_deg == HALF_TURN_DEG)
    theta = np.where(narrow, np.where(p.theta_deg > 0.5 * HALF_TURN_DEG, HALF_TURN_DEG, 0.0), p.theta_deg)
    index = group_index(freqs_hz, ne, mode=column.mode, b_t=p.b_t, theta_deg=theta).real
    stop = np.where(along, 1.0 + y, 1.0)
    if column.mode is Mode.X:
        stop = np.where(y < 1.0, 1.0 - y, 1.0 + y)
        # beyond X = 1 the X wave of any other angle goes on as the O wave of a vertical field
        other = group_index(freqs_hz, ne, mode=Mode.O, b_t=p.b_t, theta_deg=theta).real
        index = np.where(narrow & ~along & (x > 1.0), other, index)
    gap = stop - x
    scale = np.sqrt(np.where(near > 0, np.maximum(gap, 0.0) / np.where(near > 0, near, 1.0), 1.0))
    return np.where(np.isfinite(index), index, 0.0) * scale, gap


def _near_reflection(below_km: FloatArray, slope_km: FloatArray, bend_km2: FloatArray) -> FloatArray:
    """1 - X of the O wave just below its reflection, from the shape of the layer; zero farther down, and where the slope is given as zero.

    Heights are rounded to 6e-14 km. In a coupling zone 1e-9 wide that is enough to spoil the delay, which can be tens of km.
    """
    gap = (slope_km + bend_km2 * below_km) * below_km
    return np.where((slope_km > 0) & (gap < _CLOSE_X) & (below_km < _CLOSE_KM), gap, 0.0)


def _narrow_zone_delay(column: _Column, freq_hz: float, zone: _Zone) -> float:
    """Delay in a coupling zone of vanishing width, 2 (n1 - n2)/abs(dX/dh) with the indices of a vertical field on both sides."""
    ne = density_from_plasma_frequency_m3(freq_hz)
    b = column.plasma(np.array(zone.alt_km)).b_t
    o, x = (float(refractive_index(freq_hz, ne, mode=m, b_t=b, theta_deg=0.0).real) for m in (Mode.O, Mode.X))
    jump = o if column.mode is Mode.O else x - o
    return 2.0 * jump / zone.slope_km if zone.slope_km > 0 else np.inf


def _delay(column: _Column, freqs_hz: FloatArray, top_km: FloatArray) -> FloatArray:
    """Integral of the group index from the ground to ``top_km`` for each frequency."""
    total, shape, cells = np.zeros(freqs_hz.shape), np.zeros((2, freqs_hz.size)), []
    for i, (f, top) in enumerate(zip(freqs_hz.tolist(), top_km.tolist(), strict=True)):
        zones = column.zones(f, top)
        wide = [z for z in zones if z.width >= column.cfg.min_coupling_width]
        total[i] = sum(_narrow_zone_delay(column, f, z) for z in zones if z not in wide)
        for z in wide:
            if z.alt_km == top:
                shape[:, i] = z.slope_km, z.bend_km2
        passed = [r for r in column.resonances(f) if r.alt_km < top]
        total[i] += sum(r.delay_km() for r in passed)
        cells.append(_cells(column, top, wide, passed))
    return total + _integrate(column, cells, freqs_hz, top_km, shape)


def _integrate(
    column: _Column, cells: Sequence[FloatArray], freqs_hz: FloatArray, top_km: FloatArray, shape: FloatArray
) -> FloatArray:
    """Integrate ``2 t n'(top - t^2)`` over the cells of each frequency, which are halved until they are accurate.

    ``shape`` holds the slope and the bend of the layer at each reflection, for `_near_reflection`, or zeros.
    """
    total, used = np.zeros(freqs_hz.shape), np.zeros(freqs_hz.shape, dtype=np.int64)
    a, b = np.concatenate([np.zeros((2, 0)), *cells], axis=1)
    ray = np.repeat(np.arange(len(cells)), [c.shape[1] for c in cells])
    limit = int(column.cfg.max_cells)
    while a.size:
        used += np.bincount(ray, minlength=used.size)
        if (used > limit).any():
            raise ConvergenceError(
                f"the delay at {freqs_hz[used > limit]} Hz needs more than {limit} cells: the profile is too rough"
            )
        t = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * _NODES
        alt = np.maximum(top_km[ray, None] - t**2, 0.0)
        index, gap = _group_index(
            column, np.broadcast_to(freqs_hz[ray, None], t.shape), alt, _near_reflection(t**2, *shape[:, ray, None])
        )
        value = 2.0 * t * index
        rounding = _ROUNDING / np.maximum(np.abs(gap), 0.1 * _ROUNDING)
        fine, coarse, noise = (0.5 * (b - a) * v for v in (value @ _KRONROD, value @ _GAUSS, (value * rounding) @ _KRONROD))
        good = np.abs(fine - coarse) <= column.cfg.tol_km + noise
        np.add.at(total, ray[good], fine[good])
        a, b, ray = a[~good], b[~good], ray[~good]
        middle = 0.5 * (a + b)
        a, b, ray = np.concatenate([a, middle]), np.concatenate([middle, b]), np.tile(ray, 2)
    return total


def _cells(column: _Column, top_km: float, zones: Sequence[_Zone], resonances: Sequence[_Resonance]) -> FloatArray:
    """First cells in ``t = sqrt(top - h)``, both ends of each, without the neighbourhoods of the resonances.

    They are cut every ``panel_km``, at peaks, inside thin layers, and closer towards coupling zones and resonances.
    """
    cuts = [np.arange(0.0, top_km, column.cfg.panel_km), column.peaks, column.fine]
    narrow = [(z.alt_km, z.width / z.slope_km if z.slope_km > 0 else np.inf) for z in zones]
    left_out = [(r.alt_km, r.half_width_km) for r in resonances if r.half_width_km > 0]
    for at, first in narrow + left_out:
        n = int(np.ceil(max(0.0, np.log2(column.cfg.panel_km / first) / 2)))
        away = first * 4.0 ** np.arange(n)
        cuts += [at - away, np.array([at]), at + away]
    alt = np.unique(np.concatenate(cuts))
    alt = np.append(alt[(alt >= 0.0) & (alt < top_km)], top_km)
    middle, keep = 0.5 * (alt[1:] + alt[:-1]), np.ones(alt.size - 1, dtype=np.bool_)
    for at, half_width in left_out:
        keep &= np.abs(middle - at) > half_width
    t = np.sqrt(top_km - alt)
    return np.stack([t[1:], t[:-1]])[:, keep]


def _sound(column: _Column, freqs_hz: FloatArray) -> tuple[FloatArray, FloatArray, npt.NDArray[np.object_]]:
    """Virtual height, true height and status of each frequency."""
    height, status = column.reflect(freqs_hz)
    virtual = np.full(freqs_hz.shape, np.nan)
    echo = np.isfinite(height)
    virtual[echo] = _delay(column, freqs_hz[echo], height[echo])
    return virtual, height, status


def _frequencies(freqs_hz: npt.ArrayLike) -> FloatArray:
    f = np.asarray(freqs_hz, dtype=float)
    if not np.all(np.isfinite(f) & (f > 0)):
        raise InputError("frequencies must be positive")
    return f


def _site(lat_deg: float, lon_deg: float, time_s: float) -> tuple[float, float, float]:
    site = float(lat_deg), float(lon_deg), float(time_s)
    if not np.all(np.isfinite(site)) or abs(site[0]) > 90.0:  # noqa: PLR2004 - a latitude
        raise InputError(f"bad position or time: lat_deg={lat_deg}, lon_deg={lon_deg}, time_s={time_s}")
    lat, lon, time_s = site
    return lat, lon if abs(lon) <= HALF_TURN_DEG else (lon + HALF_TURN_DEG) % 360.0 - HALF_TURN_DEG, time_s


def reflection_height_km(
    medium: Medium,
    freq_hz: float,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode = Mode.ISOTROPIC,
    time_s: float = 0.0,
    scan_step_km: float | None = None,
    params: ParameterSet | None = None,
) -> float:
    """Height where a vertical wave is reflected, km; NaN if it is not (`ionogram` says why).

    Parameters
    ----------
    medium
        The ionosphere.
    freq_hz
        Wave frequency.
    lat_deg, lon_deg, time_s
        Site of the sounder, and the time given to the medium. The medium gets the longitude within -180 to 180.
    mode
        Wave mode; the conditions are at the top of this module.
    scan_step_km
        Heights at which layers are looked for (None: ``vertical.scan_step_km``). A thinner layer is seen only
        if the medium declares it (`skymamba.contracts.thin_layers`).
    params
        Settings (None: the shipped ones). Arguments win over them.
    """
    cfg = Settings.read(params, scan_step_km=scan_step_km)
    column = _Column(medium, mode, _site(lat_deg, lon_deg, time_s), cfg)
    return float(column.reflect(_frequencies(freq_hz).reshape(1))[0][0])


def virtual_height_km(
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode = Mode.ISOTROPIC,
    time_s: float = 0.0,
    scan_step_km: float | None = None,
    tol_km: float | None = None,
    params: ParameterSet | None = None,
) -> FloatArray:
    """Virtual height of vertical echoes, km, in the shape of ``freqs_hz``; NaN where there is no echo.

    Parameters
    ----------
    medium, lat_deg, lon_deg, mode, time_s, scan_step_km, params
        As in `reflection_height_km`.
    freqs_hz
        Wave frequencies.
    tol_km
        Error allowed in one integration cell (None: ``vertical.tol_km``).
    """
    f = _frequencies(freqs_hz)
    cfg = Settings.read(params, scan_step_km=scan_step_km, tol_km=tol_km)
    column = _Column(medium, mode, _site(lat_deg, lon_deg, time_s), cfg)
    return _sound(column, f.ravel())[0].reshape(f.shape)


def ionogram(
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    lat_deg: float,
    lon_deg: float,
    modes: Sequence[Mode] = (Mode.O, Mode.X),
    time_s: float = 0.0,
    scan_step_km: float | None = None,
    tol_km: float | None = None,
    params: ParameterSet | None = None,
) -> Ionogram:
    """Virtual heights, true heights and status of every frequency and mode (arguments as in `virtual_height_km`)."""
    f = np.atleast_1d(_frequencies(freqs_hz))
    if f.ndim != 1:
        raise InputError(f"freqs_hz must be one-dimensional, got shape {f.shape}")
    kinds = tuple(Mode(m) for m in modes)
    if not kinds:
        raise InputError("modes is empty")
    cfg = Settings.read(params, scan_step_km=scan_step_km, tol_km=tol_km)
    site = _site(lat_deg, lon_deg, time_s)
    rows = [_sound(_Column(medium, m, site, cfg), f) for m in kinds]
    meta = {
        "solver": "skymamba.raytrace.vertical",
        "lat_deg": site[0],
        "lon_deg": site[1],
        "time_s": site[2],
        "settings": {x.name: getattr(cfg, x.name) for x in fields(cfg)},
        "parameters": (default_parameters() if params is None else params).fingerprint(),
    }
    virtual, height, status = (np.stack(column) for column in zip(*rows, strict=True))
    return Ionogram(f, kinds, virtual, height, status, meta)


def layer_peaks(
    medium: Medium,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode = Mode.ISOTROPIC,
    time_s: float = 0.0,
    scan_step_km: float | None = None,
    params: ParameterSet | None = None,
) -> LayerPeaks:
    """Critical frequencies (foE, foF2, fxF2, ...) from the ground up, with the height of each peak.

    A layer hidden behind a denser one below it is left out. For the X mode these are the peaks of fx, valid above the gyrofrequency.
    Both arrays are empty if there is no peak, and also for a site or a time outside the medium: `ionogram` tells the two apart.
    Arguments as in `reflection_height_km`.
    """
    cfg = Settings.read(params, scan_step_km=scan_step_km)
    column = _Column(medium, mode, _site(lat_deg, lon_deg, time_s), cfg)
    if not column.scan.size:
        return LayerPeaks(np.zeros(0), np.zeros(0))
    alt = np.unique(column.find_peaks(0))
    critical = column.levels(alt).cutoff_hz
    ground = column.levels(column.scan[:1]).cutoff_hz
    below = np.maximum.accumulate(np.concatenate([ground, critical]))[:-1]
    return LayerPeaks(alt[critical > below], critical[critical > below])


__all__ = ["Ionogram", "LayerPeaks", "ionogram", "layer_peaks", "reflection_height_km", "virtual_height_km"]
