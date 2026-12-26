# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Phase screens: forward propagation through weak irregularities, such as a plasma bubble well above its critical frequency.

The field on a horizontal line is carried from height to height. Between screens it is split into plane waves (angular spectrum), each with
its exact vertical wavenumber in the mean refractive index (mean over the power of the wave); at a screen it takes up the phase of the
electrons there, :math:`-k \int (n - \bar n)\,dz`. One transverse
dimension, one field component (across the plane), no magnetic field, no collisions. Waves scattered backwards are left out.

A window has two edges where waves would come back in on the other side. They are damped in a strip on each side; a plane wave
fills the strips and loses the power there, and its new edges diffract inwards by a few times :math:`\sqrt{\lambda z}`. For a plane wave
it is better to make the irregularities periodic in x and to set ``phase_screen.edge_fraction`` to 0: the result is then exact at the edges.

Every function checks its own validity and warns: angles (``max_angle_deg``), power lost at the edges, sampling of the phase, departure of
the refractive index from its mean, and reflection. What no check sees is the error of the split step when strong focusing stays below the
largest angle: at 50 MHz, X = 0.05 modulated by 30 % with a period of 600 m focuses to an intensity of 5.9 after 3 km, where the error is
0.11, and smaller steps do not reduce it. The method is that of Knepp (1983, Proc. IEEE 71, 722), here without his parabolic approximation
in the free-space part (from memory).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import C_M_S, EPS0_F_M, ME_KG, QE_C
from ..contracts import ComplexArray, FloatArray, WaveField
from ..errors import AccuracyWarning, GridError, InputError, ValidityWarning
from ..parameters import ParameterSet, default_parameters
from ..units import plasma_frequency_hz
from .layers1d import Z0_OHM

_MIN_POINTS = 8
_UNIFORM = 1.0e-6  # largest relative difference between spacings
_NYQUIST_PART = 0.9  # power above this part of the band counts as badly sampled
_DARK = 1.0e-3  # points with less than this part of the largest amplitude are left out of the checks
_STEPS_PER_STRIP = 4  # damping steps while a wave at the largest angle crosses a strip


@dataclass(frozen=True)
class ScreenResult:
    """Field on a horizontal line."""

    freq_hz: float
    x_m: FloatArray
    field_v_m: ComplexArray
    """Electric field across the plane of propagation, with its full phase, for exp(+i omega t)."""
    edge_loss: float
    """Part of the incoming power damped at the edges."""
    evanescent_loss: float
    """Part of the incoming power in waves too steep to propagate."""
    wide_angle_power: float
    """Part of the outgoing power beyond ``phase_screen.max_angle_deg``."""

    def wave_field(self, z_km: float, azimuth_deg: float = 90.0) -> WaveField:
        """Return the field with its magnetic part, in free space at the height ``z_km``."""
        k = 2.0 * np.pi * self.freq_hz / C_M_S
        kappa = _wavenumbers(self.x_m)
        spectrum = np.fft.fft(self.field_v_m)
        h = np.zeros((self.x_m.size, 3), dtype=np.complex128)
        h[:, 0] = np.fft.ifft(-_vertical(k, kappa) / k * spectrum) / Z0_OHM
        h[:, 2] = np.fft.ifft(-kappa / k * spectrum) / Z0_OHM
        e = np.zeros_like(h)
        e[:, 1] = self.field_v_m
        return WaveField(self.freq_hz, self.x_m / 1e3, np.full(self.x_m.size, z_km), e, h, azimuth_deg=azimuth_deg)


def screen_phase_rad(column_m2: npt.ArrayLike, freq_hz: float) -> FloatArray:
    """Phase that a thin screen adds, ``r_e lambda N`` for an electron column N (m^-2): positive, the phase is advanced.

    To first order in the density; the field is multiplied by ``exp(+i phase)``.
    """
    return np.asarray(QE_C**2 / (4.0 * np.pi * EPS0_F_M * ME_KG * C_M_S * freq_hz) * np.asarray(column_m2, dtype=float))


def _wavenumbers(x: FloatArray) -> FloatArray:
    return np.asarray(2.0 * np.pi * np.fft.fftfreq(x.size, (x[-1] - x[0]) / (x.size - 1)))


def _vertical(k: float, kappa: FloatArray) -> ComplexArray:
    """Vertical wavenumber; imaginary part negative, so that steep waves decay."""
    return np.asarray(np.conj(np.sqrt((k * k - kappa * kappa).astype(np.complex128))))


class _Beam:
    """A field on its way up, with the account of its power."""

    def __init__(self, x_m: npt.ArrayLike, field: npt.ArrayLike, freq_hz: float, params: ParameterSet | None) -> None:
        x, u = np.asarray(x_m, dtype=float), np.asarray(field, dtype=np.complex128)
        if x.ndim != 1 or x.size < _MIN_POINTS:
            raise GridError(f"x_m must be one-dimensional with at least {_MIN_POINTS} points")
        dx = np.diff(x)
        if not np.isfinite(x).all() or dx.min() <= 0 or dx.max() - dx.min() > _UNIFORM * dx.mean():
            raise GridError("x_m must be increasing with equal spacing")
        if u.shape != x.shape or not np.isfinite(u).all() or not (np.abs(u) > 0).any():
            raise InputError("the field must be finite, not zero everywhere, and have one value for each x_m")
        if not 0 < freq_hz < np.inf:
            raise InputError("freq_hz must be positive")
        self.x, self.u, self.freq = x, u, float(freq_hz)
        self.q = params or default_parameters()
        self.k0 = 2.0 * np.pi * self.freq / C_M_S
        self.kappa = _wavenumbers(x)
        self.power_in = self.power()
        self.steep = 0.0
        self.damped = 0.0
        self._strips()

    def power(self) -> float:
        """Sum of the squared field."""
        return float(np.sum(np.abs(self.u) ** 2))

    def lit(self) -> npt.NDArray[np.bool_]:
        """Points where the field is not negligible."""
        size = np.abs(self.u)
        return np.asarray(size > _DARK * size.max())

    def _strips(self) -> None:
        """Damping per metre of height at each point, and the longest step between dampings."""
        part = self.q.number("phase_screen.edge_fraction")
        if not 0 <= part < 0.5:  # noqa: PLR2004
            raise InputError("phase_screen.edge_fraction must be from 0 to below 0.5")
        self.sine = np.sin(np.radians(self.q.number("phase_screen.max_angle_deg")))
        width = part * (self.x[-1] - self.x[0])
        self.longest = np.inf
        self.rate = np.zeros(self.x.size)
        if part > 0:
            depth = np.maximum(np.maximum(self.x[0] + width - self.x, self.x - self.x[-1] + width) / width, 0.0)
            self.rate = self.q.number("phase_screen.edge_damping_np") * depth**2 / width
            self.longest = width * np.sqrt(1.0 - self.sine**2) / self.sine / _STEPS_PER_STRIP

    def climb(self, distance: float, index: float = 1.0) -> None:
        """Uniform medium of the given refractive index over a distance."""
        steps = max(1, int(np.ceil(distance / self.longest)))
        turn = np.exp(-1j * _vertical(self.k0 * index, self.kappa) * distance / steps)
        fade = np.exp(-self.rate * distance / steps)
        for _ in range(steps):
            before = self.power()
            self.u = np.fft.ifft(turn * np.fft.fft(self.u))
            middle = self.power()
            self.u = self.u * fade
            self.steep += before - middle
            self.damped += middle - self.power()

    def screen(self, phase: FloatArray) -> None:
        """Multiply by exp(i phase), after a check that the points follow the phase."""
        lit = self.lit()
        jump = float(np.abs(np.diff(phase)).max(initial=0.0, where=lit[1:] & lit[:-1]))
        if jump > self.q.number("phase_screen.max_phase_step_rad"):
            warnings.warn(
                f"the phase of a screen changes by {jump:.2g} rad between points: x_m is too coarse",
                AccuracyWarning,
                stacklevel=4,
            )
        self.u = self.u * np.exp(1j * phase)

    def result(self) -> ScreenResult:
        """Close the account and warn if a part of the power that matters went where the method is not valid."""
        spectrum = np.abs(np.fft.fft(self.u)) ** 2
        cut = min(self.k0 * self.sine, _NYQUIST_PART * np.abs(self.kappa).max())
        wide = float(spectrum[np.abs(self.kappa) > cut].sum() / max(spectrum.sum(), np.finfo(float).tiny))
        edge, steep = self.damped / self.power_in, self.steep / self.power_in
        if max(wide, steep) > self.q.number("phase_screen.max_wide_angle_power"):
            angle = np.degrees(np.arcsin(min(cut / self.k0, 1.0)))
            warnings.warn(
                f"{100 * max(wide, steep):.2g} % of the power is beyond {angle:.3g} degrees", AccuracyWarning, stacklevel=3
            )
        if edge > self.q.number("phase_screen.max_edge_loss"):
            warnings.warn(f"{100 * edge:.2g} % of the power was damped at the edges of the window", AccuracyWarning, stacklevel=3)
        return ScreenResult(self.freq, self.x, self.u, edge, steep, wide)


def thin_screen(
    x_m: npt.ArrayLike,
    phase_rad: npt.ArrayLike,
    freq_hz: float,
    distance_m: float,
    *,
    field: npt.ArrayLike | None = None,
    params: ParameterSet | None = None,
) -> ScreenResult:
    """Pass one thin screen, then free space.

    Parameters
    ----------
    x_m : array_like
        ``n`` equally spaced horizontal positions, m. The window is periodic with the period n times the spacing.
    phase_rad : array_like
        Phase added by the screen at each position (`screen_phase_rad`); 0 for free space only.
    freq_hz : float
        Wave frequency, Hz.
    distance_m : float
        Distance from the screen, m.
    field : array_like, optional
        Complex field arriving at the screen, V/m. None: a plane wave of 1 V/m going straight up.
    params : ParameterSet, optional
        Settings ``phase_screen.*``.

    Returns
    -------
    ScreenResult
        Field at that distance.
    """
    beam = _Beam(x_m, np.ones(np.shape(x_m)) if field is None else field, freq_hz, params)
    phase = np.asarray(phase_rad, dtype=float)
    if phase.shape not in {(), beam.x.shape} or not np.isfinite(phase).all():
        raise InputError(f"phase_rad must be finite with shape {beam.x.shape}, got shape {phase.shape}")
    if not 0 <= distance_m < np.inf:
        raise InputError("distance_m must not be negative")
    beam.screen(np.broadcast_to(phase, beam.x.shape))
    beam.climb(distance_m)
    return beam.result()


def _index(ne_m3: npt.ArrayLike, z: FloatArray, beam: _Beam) -> FloatArray:
    """Refractive index of each slab between heights, from the mean density of its two faces."""
    ne = np.asarray(ne_m3, dtype=float)
    if ne.shape != (z.size, beam.x.size) or not np.isfinite(ne).all() or (ne < 0).any():
        raise InputError(f"ne_m3 must be finite, not negative, with shape {(z.size, beam.x.size)}; got shape {ne.shape}")
    x = (plasma_frequency_hz(0.5 * (ne[1:] + ne[:-1])) / beam.freq) ** 2
    if np.max(x) >= 1:
        raise InputError("the plasma frequency exceeds the wave frequency: the wave is reflected, which phase screens leave out")
    return np.asarray(np.sqrt(1.0 - x))


def _reflected_power(ne: FloatArray, z: FloatArray, beam: _Beam) -> float:
    """Estimate of the reflected part of the power, for the density averaged over the incoming wave and free space below and above.

    First-order (single) reflection: the integral of -(dn/dz)/(2 n) exp(-2 i k int n dz) for straight lines between the heights, and the
    jumps at the two ends; the three powers are added.
    """
    x = (plasma_frequency_hz(np.average(ne, axis=1, weights=np.abs(beam.u) ** 2)) / beam.freq) ** 2
    n = np.sqrt(np.maximum(1.0 - x, 0.0))
    total = np.maximum(n[1:] + n[:-1], np.finfo(float).tiny)
    turn = beam.k0 * total * np.diff(z)  # phase there and back
    middle = np.cumsum(turn) - 0.5 * turn
    inside = np.sum((n[:-1] - n[1:]) / total * np.sinc(turn / (2.0 * np.pi)) * np.exp(-1j * middle))
    ends = (1.0 - n[[0, -1]]) / (1.0 + n[[0, -1]])
    return float(abs(inside) ** 2 + np.sum(ends**2))


def multiple_screens(
    x_m: npt.ArrayLike,
    z_m: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    freq_hz: float,
    *,
    field: npt.ArrayLike | None = None,
    params: ParameterSet | None = None,
) -> ScreenResult:
    """Go up through a layer of irregularities, one screen in the middle of each pair of heights (split step, second order in the spacing).

    Reflection is left out, at the two ends as well, where free space is assumed; a warning tells when it matters.

    Parameters
    ----------
    x_m : array_like
        ``n`` equally spaced horizontal positions, m.
    z_m : array_like
        ``m`` increasing heights, m.
    ne_m3 : array_like
        Electron density, m^-3, shape ``(m, n)``.
    freq_hz, field, params
        As in `thin_screen`; ``field`` is the one at ``z_m[0]``.

    Returns
    -------
    ScreenResult
        Field at ``z_m[-1]``. Carry it on through free space with `thin_screen` and no phase.
    """
    beam = _Beam(x_m, np.ones(np.shape(x_m)) if field is None else field, freq_hz, params)
    z = np.asarray(z_m, dtype=float)
    if z.ndim != 1 or z.size < 2 or not np.isfinite(z).all() or (np.diff(z) <= 0).any():  # noqa: PLR2004
        raise GridError("z_m must be one-dimensional and increasing, with at least two heights")
    slabs = _index(ne_m3, z, beam)
    echo = _reflected_power(np.asarray(ne_m3, dtype=float), z, beam)
    change = 0.0
    for n, dz in zip(slabs, np.diff(z), strict=True):
        mean = float(np.average(n, weights=np.abs(beam.u) ** 2))  # where the wave is
        change = max(change, float(np.max(np.abs(n - mean), where=beam.lit(), initial=0.0)))
        beam.climb(0.5 * dz, mean)
        beam.screen(-beam.k0 * (n - mean) * dz)
        beam.climb(0.5 * dz, mean)
    if echo > beam.q.number("phase_screen.max_reflected_power"):
        warnings.warn(
            f"about {100 * min(echo, 1.0):.2g} % of the power is reflected, which is left out", ValidityWarning, stacklevel=2
        )
    if change > beam.q.number("phase_screen.max_index_change"):
        warnings.warn(f"the refractive index departs from its mean by {change:.2g}", ValidityWarning, stacklevel=2)
    return beam.result()


__all__ = ["ScreenResult", "multiple_screens", "screen_phase_rad", "thin_screen"]
