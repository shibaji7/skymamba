# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Scintillation indices of a complex field sampled at equal steps, in space or in time.

``spacing`` is the step between samples, and every result is in its unit: metres give a decorrelation distance and cycles per metre,
seconds give a decorrelation time and Hz. All averages are over the series given, so leave out the parts of a window where the field was
damped (`interior`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import fft, signal

from ..contracts import FloatArray
from ..errors import AccuracyWarning, GridError, InputError, ValidityWarning
from ..parameters import ParameterSet, default_parameters

_MIN_POINTS = 8
_MIN_FIT = 3
_FLAT = 1.0e-24  # variance, as a part of the mean square, that is only rounding
_HANN_LINES = 1.0 + 2.0 * ((2.0 / 3.0) ** 2 + (1.0 / 6.0) ** 2)  # neighbouring lines of a Hann periodogram are correlated


def interior(n: int, spacing: float, margin: float) -> slice:
    """Part of a window of ``n`` points that is at least ``margin`` away from both ends.

    For a window of `skymamba.fullwave.phase_screen` with damped edges, take the width of the damped strip plus a few times
    ``sqrt(wavelength * distance)``.
    """
    _require_spacing(spacing)
    if not 0 <= margin < np.inf:
        raise InputError("margin must be finite and not negative")
    cut = int(np.ceil(margin / spacing - 1e-9))
    if n - 2 * cut < _MIN_POINTS:
        raise GridError(f"a margin of {margin:g} on each side leaves fewer than {_MIN_POINTS} of {n} points")
    return slice(cut, n - cut)


def _require_spacing(spacing: float) -> None:
    if not 0 < spacing < np.inf:
        raise InputError("spacing must be positive")


def _series(values: npt.ArrayLike, spacing: float = 1.0) -> npt.NDArray[np.inexact]:
    _require_spacing(spacing)
    v = np.asarray(values)
    v = v.astype(np.complex128 if np.iscomplexobj(v) else np.float64)
    if v.ndim != 1 or v.size < _MIN_POINTS or not np.isfinite(v).all():
        raise InputError(f"the series must be one-dimensional and finite, with at least {_MIN_POINTS} values")
    return v


def s4_index(field: npt.ArrayLike) -> float:
    """Standard deviation of the intensity ``|field|^2`` divided by its mean. Nothing is detrended."""
    intensity = np.abs(_series(field)) ** 2
    mean = intensity.mean()
    if mean == 0:
        raise InputError("the field is zero everywhere")
    return float(intensity.std() / mean)


def sigma_phi_rad(field: npt.ArrayLike, spacing: float, *, cutoff: float | None, params: ParameterSet | None = None) -> float:
    r"""Standard deviation of the unwrapped phase, rad.

    Parameters
    ----------
    field : array_like
        Complex field.
    spacing : float
        Step between samples.
    cutoff : float or None
        Cut-off of the detrending filter, cycles per unit of ``spacing``. The filter is a Butterworth high-pass of the order
        ``scintillation.detrend_order`` (m), run forwards and backwards: it does not shift the phase, and multiplies a wave of frequency f
        by :math:`1/(1 + (f_c/f)^{2m})`, one half at the cut-off. **None: no detrending**, only the mean is taken off; for a
        power-law spectrum the result then grows with the length of the series.
    params : ParameterSet, optional
        Settings ``scintillation.*``.

    Notes
    -----
    Deep fades make the phase jump by up to half a turn. A warning is given when neighbours differ so much that the phase cannot be
    followed with certainty.
    """
    q = params or default_parameters()
    u = _series(field, spacing)
    if (u == 0).any():
        raise InputError("the phase of a zero field is not defined")
    phase = np.unwrap(np.angle(u))
    jump = float(np.abs(np.diff(phase)).max())
    if jump > q.number("scintillation.max_phase_step_rad"):
        warnings.warn(f"the phase changes by {jump:.2g} rad between neighbours: it may be lost", AccuracyWarning, stacklevel=2)
    if cutoff is None:
        return float(phase.std())
    if not 0 < cutoff < 0.5 / spacing:
        raise InputError(f"cutoff must be above 0 and below the largest frequency of the series, {0.5 / spacing:g}")
    periods = u.size * spacing * cutoff
    if periods < q.number("scintillation.min_detrend_periods"):
        warnings.warn(f"the series is only {periods:.2g} periods of the cut-off long", AccuracyWarning, stacklevel=2)
    sos = signal.butter(int(q.number("scintillation.detrend_order")), cutoff, "highpass", fs=1.0 / spacing, output="sos")
    pad = min(u.size - 1, int(np.ceil(1.0 / (cutoff * spacing))))  # one period of the cut-off
    return float(np.std(signal.sosfiltfilt(sos, phase - phase.mean(), padlen=pad)))


def decorrelation_length(
    values: npt.ArrayLike, spacing: float, *, level: float | None = None, params: ParameterSet | None = None
) -> float:
    """Shortest lag at which the autocorrelation has fallen to ``level``, in the unit of ``spacing``.

    Parameters
    ----------
    values : array_like
        The series: the intensity ``abs(field)**2``, or the complex field itself. Its mean is taken off. The two give different lengths.
    spacing : float
        Step between samples: metres give a distance, seconds a time.
    level : float, optional
        Between 0 and 1. None: ``scintillation.decorrelation_level``.
    params : ParameterSet, optional
        Settings ``scintillation.*``.

    Returns
    -------
    float
        Straight-line interpolation between samples. An `AccuracyWarning` says that the series holds few decorrelation lengths: the result
        then follows the length of the series, as it does for a slow trend. NaN with a `ValidityWarning` for a constant series.
    """
    v = _series(values, spacing)
    q = params or default_parameters()
    wanted = q.number("scintillation.decorrelation_level") if level is None else level
    if not 0 < wanted < 1:
        raise InputError("level must be between 0 and 1")
    d = v - v.mean()
    if np.mean(np.abs(d) ** 2) <= _FLAT * np.mean(np.abs(v) ** 2):
        warnings.warn("the series is constant: it has no decorrelation length", ValidityWarning, stacklevel=2)
        return float("nan")
    power = np.abs(fft.fft(d, fft.next_fast_len(2 * v.size))) ** 2
    r = np.real(fft.ifft(power))[: v.size] / (v.size - np.arange(v.size))
    r = r / r[0]
    i = int(np.argmax(r <= wanted))  # there is one: the mean is taken off, so that some lags are negative
    length = i - 1 + (r[i - 1] - wanted) / (r[i - 1] - r[i])
    if length * q.number("scintillation.min_decorrelation_lengths") > v.size:
        warnings.warn(f"the series is only {v.size / length:.2g} decorrelation lengths long", AccuracyWarning, stacklevel=2)
    return float(spacing * length)


@dataclass(frozen=True)
class Slope:
    """Power law fitted to a part of a spectrum."""

    index: float
    """``p`` in ``power ~ frequency^-p``."""
    standard_error: float
    """From the scatter about the line. It does not include the bias from a spectrum that is not a power law in the range."""
    low: float
    high: float
    lines: int
    """Number of frequencies used."""


@dataclass(frozen=True)
class Spectrum:
    """One-sided power spectral density of a real series."""

    frequency: FloatArray
    """Cycles per unit of the spacing, without zero."""
    power: FloatArray
    """Its sum times the frequency step is the variance of the series, as weighted by the Hann window."""

    def slope(self, low: float, high: float) -> Slope:
        """Least-squares line through the logarithms for ``low <= frequency <= high``.

        Every line of the spectrum counts the same, so the upper end of the range weighs more. The standard error allows for the
        correlation between neighbouring lines that the Hann window makes.
        """
        use = (self.frequency >= low) & (self.frequency <= high) & (self.power > 0)
        n = int(use.sum())
        if not 0 < low < high or n < _MIN_FIT:
            raise InputError(f"a fit needs 0 < low < high and at least {_MIN_FIT} frequencies between them, got {n}")
        x, y = np.log(self.frequency[use]), np.log(self.power[use])
        x = x - x.mean()
        b = float(np.sum(x * y) / np.sum(x * x))
        rest = y - y.mean() - b * x
        error = float(np.sqrt(_HANN_LINES * np.sum(rest**2) / (n - 2) / np.sum(x * x)))
        return Slope(-b, error, float(low), float(high), n)


def intensity_spectrum(field: npt.ArrayLike, spacing: float) -> Spectrum:
    """Spectrum of ``|field|^2`` divided by its mean: Hann window, mean taken off, one periodogram.

    The sum of the power times the frequency step is close to ``s4_index(field)**2``. One periodogram scatters by 100 % at each frequency;
    average the powers of several seeds for a smooth curve.
    """
    intensity = np.abs(_series(field, spacing)) ** 2
    if intensity.mean() == 0:
        raise InputError("the field is zero everywhere")
    f, p = signal.periodogram(intensity / intensity.mean(), 1.0 / spacing, window="hann", detrend="constant")
    return Spectrum(f[1:], p[1:])


__all__ = ["Slope", "Spectrum", "decorrelation_length", "intensity_spectrum", "interior", "s4_index", "sigma_phi_rad"]
