# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The geomagnetic field as a vector (east, north, up) in tesla: a tilted dipole (`DipoleField`) and the IGRF (`IgrfField`).

Both follow from the potential of the main field in spherical harmonics (Alken et al. 2021, IGRF 13th generation, Earth Planets
Space 73, 49, eq. 1). The Earth of the package is a sphere, so the latitude given is used as the geocentric latitude, and the
distance from the centre is ``RE_KM + alt_km``. Taking a geodetic latitude for it shifts a point by up to 0.19 degrees and 14
km, which changes the field by less than about 1 %.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray
from ..errors import DataError, InputError
from ..parameters import ParameterSet, default_parameters

_IGRF_14 = Path(__file__).resolve().parents[1] / "data" / "IGRF14.shc"
_BLOCK = 1024  # points at a time: they stay in the cache of the processor, and the matrix products start no threads


def decimal_year(date: dt.datetime) -> float:
    """Year with its fraction. A date without a time zone is UTC."""
    if date.tzinfo is not None:
        date = date.astimezone(dt.UTC).replace(tzinfo=None)
    start, end = dt.datetime(date.year, 1, 1), dt.datetime(date.year + 1, 1, 1)
    return date.year + (date - start) / (end - start)


class _Harmonics:
    """The sum over the harmonics, for coefficients ``g[n, m]``, ``h[n, m]`` in nT.

    The Schmidt semi-normalised Legendre functions are ``P[n, m] = sin(theta)^m Q[n, m](cos(theta))``. The polynomials Q follow from the
    recurrence in the degree, for all orders at once: that is what makes a call for one point fast. Without the powers of the sine
    nothing is divided by it, so the poles are ordinary points.

    Three things keep the work small. ``(a / r)^(n + 2) Q[n, m]`` obeys the same recurrence, so the distance costs nothing extra. Divided by
    the constant ``size[n, m]`` (this is R), one of its two coefficients is one. And Q is a multiple of the m-th derivative of a Legendre
    polynomial, so its slope is ``sqrt((n - m)(n + m + 1)) Q[n, m + 1]``, less by the square root of two for m = 0, where the
    normalisation differs.
    """

    def __init__(self, g: FloatArray, h: FloatArray, radius_km: float) -> None:
        self.radius_km, count = radius_km, len(g)
        self.gh = np.stack([g, h])
        self.order = np.arange(count, dtype=float)[:, None]
        n, m = self.order, self.order[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            below = 1.0 / np.sqrt(np.where(n > m, n**2 - m**2, np.inf))
        a = (2.0 * n - 1.0) * below  # Q[n, m] = a cos(theta) Q[n - 1, m] - b Q[n - 2, m] for m < n
        b = np.sqrt(np.maximum((n - 1.0) ** 2 - m**2, 0.0)) * below
        ratio = np.ones(count)
        ratio[2:] = np.sqrt((2.0 * m[2:] - 1.0) / (2.0 * m[2:]))
        first = np.cumprod(ratio)  # Q[m, m]
        size = np.cumprod(np.where(n > m, a, np.where(n == m, first, 1.0)), axis=0)
        self.back = np.zeros((count, count))  # R[n, m] = cos(theta) a / r R[n - 1, m] - back (a / r)^2 R[n - 2, m]
        self.back[2:] = b[2:] * size[:-2] / size[2:]
        slope = np.sqrt(np.maximum((n - m) * (n + m + 1.0), 0.0))
        slope[:, 0] /= np.sqrt(2.0)
        # for each order, the weights (6, n) of R[n, m] in the sums of g and h: value, part upwards, and slope of order m - 1
        self.weights = np.zeros((count, 6, count))
        for k, raw in enumerate(self.gh):
            v = raw * size
            self.weights[:, k] = v.T
            self.weights[:, 2 + k] = ((n + 1.0) * v).T
            self.weights[1:, 4 + k] = (slope * raw)[:, :-1].T * size[:, 1:].T

    def _radial(self, c: FloatArray, near: FloatArray) -> FloatArray:
        """R as an array (m, n, points), for ``cos(theta)`` and ``a / r``."""
        count = len(self.back)
        out = np.zeros((count, count, c.size))
        step, square = c * near, near**2
        power = square
        out[0, 0] = power
        for n in range(1, count):
            np.multiply(step, out[:n, n - 1], out=out[:n, n])
            if n > 1:
                before = self.back[n, : n - 1, None] * out[: n - 1, n - 2]
                before *= square
                out[: n - 1, n] -= before
            power = power * near
            out[n, n] = power
        return out

    def _block(self, lat_deg: FloatArray, lon_deg: FloatArray, alt_km: FloatArray) -> FloatArray:
        lat, phi = np.radians(np.clip(lat_deg, -90.0, 90.0)), np.radians(lon_deg)
        c, s = np.sin(lat), np.cos(lat)
        sums = self.weights @ self._radial(c, self.radius_km / (RE_KM + alt_km))
        # sin(theta)^m and sin(theta)^(m - 1), times the cosine and the sine of m phi
        turn = np.exp(1j * phi)
        wave = np.empty((len(self.back), c.size), dtype=complex)
        wave[0], wave[1:] = 1.0, s * turn
        np.cumprod(wave, axis=0, out=wave)
        less = wave[:-1] * turn * self.order[1:]
        up = np.einsum("mp,mp->p", wave.real, sums[:, 2]) + np.einsum("mp,mp->p", wave.imag, sums[:, 3])
        slope = np.einsum("mp,mp->p", wave.real[:-1], sums[1:, 4]) + np.einsum("mp,mp->p", wave.imag[:-1], sums[1:, 5])
        g, h = sums[1:, 0], sums[1:, 1]
        along = np.einsum("mp,mp->p", less.real, g) + np.einsum("mp,mp->p", less.imag, h)
        east = np.einsum("mp,mp->p", less.imag, g) - np.einsum("mp,mp->p", less.real, h)
        return np.stack([east, c * along - s * slope, up], axis=-1)

    def __call__(self, lat_deg: FloatArray, lon_deg: FloatArray, alt_km: FloatArray) -> FloatArray:
        """Field in tesla, (points, 3): east, north, up. The arguments are flat."""
        out = np.empty((lat_deg.size, 3))
        for start in range(0, lat_deg.size, _BLOCK):
            part = slice(start, start + _BLOCK)
            out[part] = self._block(lat_deg[part], lon_deg[part], alt_km[part])
        return 1.0e-9 * out


class _HarmonicField:
    """A field given by coefficients (nT) at one date."""

    def __init__(self, g: FloatArray, h: FloatArray, params: ParameterSet) -> None:
        self._sum = _Harmonics(g, h, params.number("geomagnetic.reference_radius_km"))

    def vector_t(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike) -> FloatArray:
        """Field in tesla at the points, ``S + (3,)``: east, north, up."""
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        return self._sum(lat.ravel(), lon.ravel(), alt.ravel()).reshape(*lat.shape, 3)


class DipoleField(_HarmonicField):
    """Dipole through the centre of the Earth, tilted as the first three IGRF coefficients say. Needs no other package.

    It is an approximation. Against the IGRF of 2020 at 300 km its strength is off by 15 % on average and by up to 80 % in the South
    Atlantic, and its direction by 9 degrees on average and up to 36 degrees. The coefficients (section ``geomagnetic`` of the parameters)
    hold for 2020 and change at a constant rate.

    Parameters
    ----------
    date
        UTC date of the field.
    """

    def __init__(self, date: dt.datetime, params: ParameterSet | None = None) -> None:
        p = params or default_parameters()
        self.date = date
        years = decimal_year(date) - p.number("geomagnetic.dipole_epoch_year")
        g10, g11, h11 = (
            p.number(f"geomagnetic.{k}_nt") + years * p.number(f"geomagnetic.{k}_rate_nt_yr") for k in ("g10", "g11", "h11")
        )
        super().__init__(np.array([[0.0, 0.0], [g10, g11]]), np.array([[0.0, 0.0], [0.0, h11]]), p)


class IgrfField(_HarmonicField):
    """International Geomagnetic Reference Field, degree 13.

    The coefficients are those of IGRF-14, which come with skymamba, or are read from another file in the same format (``.shc``,
    distributed by IAGA for every generation). They are linear in time between the epochs of the file, which
    are five years apart; a date outside them raises. After 2025 they are a forecast.

    Parameters
    ----------
    date
        UTC date of the field.
    coefficient_file
        A ``.shc`` file; None for IGRF-14 (1900-2030).
    """

    def __init__(self, date: dt.datetime, coefficient_file: str | Path | None = None, params: ParameterSet | None = None) -> None:
        self.date = date
        if coefficient_file is None:
            coefficient_file = _IGRF_14
        years, g, h = _read_shc(Path(coefficient_file))
        year = decimal_year(date)
        if not years[0] <= year <= years[-1]:
            raise InputError(f"{Path(coefficient_file).name} covers {years[0]:.0f} to {years[-1]:.0f}, not {date:%Y-%m-%d}")
        i = int(np.clip(np.searchsorted(years, year, side="right") - 1, 0, len(years) - 2))
        w = (year - years[i]) / (years[i + 1] - years[i])
        super().__init__((1.0 - w) * g[i] + w * g[i + 1], (1.0 - w) * h[i] + w * h[i + 1], params or default_parameters())


def _read_shc(path: Path) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Epochs and coefficients ``g[epoch, n, m]``, ``h[epoch, n, m]`` of a spherical-harmonic coefficient file."""
    try:
        rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
        n_max, years = int(rows[0][1]), np.array(rows[1], dtype=float)
        g = np.zeros((len(years), n_max + 1, n_max + 1))
        h = np.zeros_like(g)
        for row in rows[2:]:
            if row:
                n, m = int(row[0]), int(row[1])
                (h if m < 0 else g)[:, n, abs(m)] = np.array(row[2:], dtype=float)
    except OSError as e:
        raise DataError(f"cannot read the coefficient file {path}: {e.strerror}") from e
    except (ValueError, IndexError) as e:
        raise DataError(f"{path} is not a spherical-harmonic coefficient file (.shc): {e}") from e
    return years, g, h


__all__ = ["DipoleField", "IgrfField", "decimal_year"]
