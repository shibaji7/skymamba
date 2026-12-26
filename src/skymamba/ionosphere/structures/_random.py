# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Random fields in two dimensions with a power-law spectrum, and the positive density factor made from them.

White noise is filtered in Fourier space on a square periodic grid and interpolated with a cubic B-spline, so the gradient is the exact
derivative of the value and is continuous. The plane is covered with tiles: each takes its own piece of the grid, shifted, turned and
mirrored at random, so the pattern does not repeat at any fixed distance. Neighbours overlap by one outer scale, where they are added
with weights whose squares sum to 1: the variance is the same everywhere. The power spectrum in the plane is

    P(k) ~ (k0^2 + k^2)^(-(p + 1)/2) exp(-(k/ki)^2),   k0 = 2 pi / outer scale,   ki = 2 pi / inner scale,

a von Karman spectrum with a Gaussian cut-off. ``p`` is the index measured along a straight line, by a satellite or a rocket: a cut
through an isotropic field with ``k^-(p + 1)`` in the plane has the spectrum ``k^-p``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import fft

from ...contracts import FloatArray
from ...errors import InputError
from ._common import FromParameters, require_positive, shipped
from ._shapes import ramp

_SMALLEST_TILE = 2.0  # outer scales; one of them is the overlap
_SIGMAS = 6.0  # a Gaussian passes this at one point in 10^9


@dataclass(frozen=True)
class PowerLawSpectrum(FromParameters):
    """Power-law spectrum between an outer and an inner scale.

    In the plane the power is ``(k0^2 + k^2)^(-(index + 1)/2) exp(-(k/ki)^2)`` with ``k0 = 2 pi / outer_km`` and
    ``ki = 2 pi / inner_km``.
    """

    outer_km: float = shipped("irregularity.outer_km")
    """Scale above which the spectrum is flat."""
    inner_km: float = shipped("irregularity.inner_km")
    """Scale at which the power has fallen to exp(-1) of the power law."""
    index: float = shipped("irregularity.index")
    """Slope ``p`` of the spectrum ``k^-p`` measured along a straight line, as a satellite does. In the plane it is ``p + 1``."""
    tile_outer_scales: float = shipped("irregularity.tile_outer_scales")
    """Side of the square on which the field is made, in outer scales. Every place takes a piece of it, shifted, turned and mirrored at
    random: the pattern does not repeat at a fixed distance, however large the region."""
    cells_per_inner_scale: float = shipped("irregularity.cells_per_inner_scale")
    """Resolution of the grid on which the field is made."""
    max_cells: float = shipped("irregularity.max_cells")
    """Largest grid allowed, in cells along a side."""

    def __post_init__(self) -> None:
        require_positive(self, *(f.name for f in fields(self)))
        if self.inner_km >= self.outer_km:
            raise InputError(
                f"the inner scale ({self.inner_km:g} km) must be smaller than the outer scale ({self.outer_km:g} km)"
            )
        if self.tile_outer_scales < _SMALLEST_TILE:
            raise InputError(f"tile_outer_scales must be at least {_SMALLEST_TILE:g}, got {self.tile_outer_scales:g}")
        if self._cells_wanted > self.max_cells:
            raise InputError(
                f"outer scale {self.outer_km:g} km, inner scale {self.inner_km:g} km and a square of {self.tile_km:g} km "
                f"need {self._cells_wanted} cells a side, more than max_cells = {self.max_cells:g}: "
                "raise the inner scale or lower tile_outer_scales"
            )

    @property
    def tile_km(self) -> float:
        """Side of the square on which the field is made."""
        return self.tile_outer_scales * self.outer_km

    @property
    def _cells_wanted(self) -> int:
        return max(8, int(np.ceil(self.tile_km / self.inner_km * self.cells_per_inner_scale)))

    @property
    def cells(self) -> int:
        """Cells along a side of the grid."""
        return int(fft.next_fast_len(self._cells_wanted, real=True))

    @property
    def shortest_km(self) -> float:
        """Length that a solver needs to resolve: half the inner scale, so that a step of half of it is a quarter of the inner scale."""
        return 0.5 * self.inner_km

    def power(self, k_rad_km: npt.ArrayLike) -> FloatArray:
        """Power in the plane at a wavenumber in rad/km, not normalised."""
        k = np.asarray(k_rad_km, dtype=float)
        k0, ki = 2.0 * np.pi / self.outer_km, 2.0 * np.pi / self.inner_km
        return np.asarray((k0**2 + k**2) ** (-0.5 * (self.index + 1.0)) * np.exp(-((k / ki) ** 2)))


@functools.lru_cache(maxsize=4)
def _coefficients(spectrum: PowerLawSpectrum, seed: int) -> FloatArray:
    """B-spline coefficients of a field whose variance is 1 on average over the seeds."""
    n = spectrum.cells
    turn = 2.0 * np.pi * fft.fftfreq(n)
    kx, ky = np.meshgrid(turn, turn[: n // 2 + 1], indexing="ij")
    amplitude = np.sqrt(spectrum.power(np.hypot(kx, ky) * n / spectrum.tile_km))
    amplitude[0, 0] = 0.0
    twice = np.full(n // 2 + 1, 2.0)  # the half of the plane that a real transform leaves out
    twice[0] = 1.0
    if n % 2 == 0:
        twice[-1] = 1.0
    amplitude /= np.sqrt(np.sum(twice * amplitude**2) / n**2)
    amplitude /= (2.0 + np.cos(kx)) * (2.0 + np.cos(ky)) / 9.0  # the spline then passes through the filtered noise
    noise = np.random.default_rng(seed).standard_normal((n, n))
    out: FloatArray = fft.irfft2(fft.rfft2(noise) * amplitude, s=(n, n))
    out.setflags(write=False)
    return out


def _basis(t: FloatArray) -> tuple[tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    """Weights of the four cubic B-splines that reach a point at the fraction ``t`` of a cell, and their derivatives."""
    s = 1.0 - t
    t2, s2 = t * t, s * s
    w0, w3 = s2 * s / 6.0, t2 * t / 6.0
    w1 = 2.0 / 3.0 - t2 + 3.0 * w3
    d1 = t * (1.5 * t - 2.0)
    return (w0, w1, 1.0 - w0 - w1 - w3, w3), (-0.5 * s2, d1, 0.5 * s2 - d1 - 0.5 * t2, 0.5 * t2)


def _cell(u: FloatArray, n: int) -> tuple[list[npt.NDArray[np.int64]], tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    """Indices, weights and weight derivatives of the four coefficients around ``u`` (in cells). NaN gives NaN weights."""
    base = np.floor(u)
    first = np.where(np.isfinite(base), base % n, 0.0).astype(np.int64)
    return [(first + shift) % n for shift in (-1, 0, 1, 2)], *_basis(u - base)


def _interpolate(c: FloatArray, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Value and derivatives of the periodic spline with coefficients ``c``, at positions in cells."""
    n = c.shape[0]
    (ix, wx, dx), (iy, wy, dy) = _cell(x, n), _cell(y, n)
    value, along_x, along_y = (np.zeros(x.shape) for _ in range(3))
    for i in range(4):
        row = ix[i] * n
        line, slope = np.zeros(x.shape), np.zeros(x.shape)
        for j in range(4):
            q = c.take(row + iy[j])
            line += q * wy[j]
            slope += q * dy[j]
        value += wx[i] * line
        along_x += dx[i] * line
        along_y += wx[i] * slope
    return value, along_x, along_y


class _Tiling(NamedTuple):
    """Tiles along one coordinate, in units of their spacing."""

    tile: npt.NDArray[np.int64]
    overlap: npt.NDArray[np.bool_]
    """Where the tile before this one reaches."""
    weights: tuple[tuple[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]
    """Weight and its derivative, of the tile and of the one before."""


def _tiling(u: FloatArray, overlap: float) -> _Tiling:
    whole = np.floor(u)
    part = u - whole
    s, ds = ramp(part, overlap)
    angle, turn = 0.5 * np.pi * s, 0.5 * np.pi * ds
    sin, cos = np.sin(angle), np.cos(angle)
    index = np.where(np.isfinite(whole), whole, 0.0).astype(np.int64)
    return _Tiling(index, part < overlap, ((sin, cos * turn), (cos, -sin * turn)))


def _layout(i: npt.NDArray[np.int64], j: npt.NDArray[np.int64]) -> tuple[FloatArray, FloatArray, npt.NDArray[np.uint64]]:
    """Shifts (fractions of the square) and orientation (three bits) of a tile: a hash of its indices (the mixer of SplitMix64)."""
    h = i.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + j.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F) + np.uint64(1)
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    fraction = np.uint64((1 << 24) - 1)
    return (h & fraction) * 2.0**-24, ((h >> np.uint64(24)) & fraction) * 2.0**-24, h >> np.uint64(61)


@dataclass(frozen=True)
class GaussianField:
    """Seeded Gaussian random field of zero mean and unit variance."""

    spectrum: PowerLawSpectrum
    seed: int

    def __call__(self, x_km: FloatArray, y_km: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Value and derivatives along x and y (per km)."""
        shape, x, y = np.shape(x_km), np.ravel(x_km), np.ravel(y_km)
        spacing = self.spectrum.tile_km - self.spectrum.outer_km
        overlap = self.spectrum.outer_km / spacing
        across, along = _tiling(x / spacing, overlap), _tiling(y / spacing, overlap)
        value, dx, dy = (np.zeros(x.size) for _ in range(3))
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            here = (across.overlap | (a == 0)) & (along.overlap | (b == 0))
            at = slice(None) if a == b == 0 else np.flatnonzero(here)
            (wx, dwx), (wy, dwy) = ((w[at], d[at]) for w, d in (across.weights[a], along.weights[b]))
            g, gx, gy = self._piece(x[at], y[at], across.tile[at] - a, along.tile[at] - b)
            value[at] += wx * wy * g
            dx[at] += wy * (wx * gx + dwx / spacing * g)
            dy[at] += wx * (wy * gy + dwy / spacing * g)
        return value.reshape(shape), dx.reshape(shape), dy.reshape(shape)

    def _piece(
        self, x: FloatArray, y: FloatArray, i: npt.NDArray[np.int64], j: npt.NDArray[np.int64]
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The square, laid out as in the tile (i, j)."""
        c = _coefficients(self.spectrum, self.seed)
        n = c.shape[0]
        per_km = n / self.spectrum.tile_km
        shift_x, shift_y, turn = _layout(i, j)
        swap = (turn & np.uint64(1)).astype(bool)
        sx = np.where(turn & np.uint64(2), -per_km, per_km)
        sy = np.where(turn & np.uint64(4), -per_km, per_km)
        g, gu, gv = _interpolate(c, np.where(swap, y, x) * sx + n * shift_x, np.where(swap, x, y) * sy + n * shift_y)
        gu, gv = gu * sx, gv * sy
        return g, np.where(swap, gv, gu), np.where(swap, gu, gv)


def _log_rms(rms: float) -> float:
    return float(np.sqrt(np.log1p(rms**2)))


def largest_factor(rms: float) -> float:
    """What `positive_factor` exceeds at fewer than one point in 10^9."""
    s = _log_rms(rms)
    return float(np.exp(_SIGMAS * s - 0.5 * s * s))


def positive_factor(
    field: GaussianField, rms: float, x_km: FloatArray, y_km: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``exp(s g - s^2/2)`` with ``s^2 = ln(1 + rms^2)``, and its derivatives.

    ``g`` is Gaussian with unit variance, so the factor has mean 1 and standard deviation ``rms`` over the seeds and is always positive.
    """
    s = _log_rms(rms)
    g, gx, gy = field(x_km, y_km)
    f = np.exp(s * g - 0.5 * s * s)
    return f, s * f * gx, s * f * gy
