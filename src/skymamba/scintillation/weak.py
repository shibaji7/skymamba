# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Weak-scatter theory in one transverse dimension: S4 from the spectrum of the phase.

A plane wave passes a thin screen with a small phase :math:`\varphi(x)`. Behind it the field is :math:`1 + i\varphi`. Over a distance z a
wave with the transverse wavenumber :math:`\kappa` turns by :math:`\kappa^2 z/2k` against the plane wave. This turns part of the phase into
amplitude, :math:`\chi(\kappa) = -\varphi(\kappa) \sin(\kappa^2 z/2k)`, and the intensity changes by :math:`2\chi`:

.. math:: S_4^2 = 4 \int_{-\infty}^{\infty} \Phi_\varphi(\kappa)\, \sin^2\!\left(\frac{\kappa^2 z}{2k}\right) d\kappa

:math:`\Phi_\varphi` is the two-sided spectrum along x, with :math:`\int \Phi_\varphi\, d\kappa = \sigma_\varphi^2`. Terms of higher
order in the phase, and in the angle of the waves, are left out. The formulas were derived here; the tests compare them with numerical
integrals and with phase screens.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Self, TypeVar

import numpy as np
import numpy.typing as npt
from scipy.special import gamma

from ..constants import C_KM_S
from ..contracts import FloatArray
from ..errors import InputError, ValidityWarning
from ..fullwave.phase_screen import screen_phase_rad
from ..ionosphere.structures.irregularity import PowerLawSpectrum
from ..parameters import ParameterSet, default_parameters

T = TypeVar("T", np.float64, np.complex128)

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(200)
_LAYER_NODES, _LAYER_WEIGHTS = np.polynomial.legendre.leggauss(24)
_INNER_REACH = 6.5  # exp(-6.5^2) is below rounding
_SMALLEST = 1.0e-17
_LOW_INDEX, _HIGH_INDEX = 1.0, 5.0  # the integral over a pure power law converges between them
_POLE, _NEAR_POLE = 3.0, 1.0e-4


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not 0 < value < np.inf:
            raise InputError(f"{name} must be positive and finite, got {value!r}")


def _panel(low: float, high: float) -> tuple[FloatArray, FloatArray]:
    """Points and weights of a Gauss-Legendre rule."""
    half = 0.5 * (high - low)
    return np.asarray(low + half * (_NODES + 1.0)), np.asarray(half * _WEIGHTS)


@dataclass(frozen=True)
class PhaseSpectrum:
    r"""Spectrum of the phase of a screen along x: :math:`\Phi \propto (k_0^2 + \kappa^2)^{-p/2} \exp(-\kappa^2/k_i^2)`.

    :math:`k_0 = 2\pi/` outer scale and :math:`k_i = 2\pi/` inner scale, as in
    `skymamba.ionosphere.structures.irregularity.PowerLawSpectrum`.
    """

    rms_rad: float
    """Standard deviation of the phase over all scales."""
    outer_km: float
    inner_km: float
    index: float
    """``p``, above 1. It is 1 more than the index of the density measured along a line."""

    def __post_init__(self) -> None:
        _positive(rms_rad=self.rms_rad, outer_km=self.outer_km, inner_km=self.inner_km, index=self.index)
        if self.inner_km >= self.outer_km or self.index <= _LOW_INDEX:
            raise InputError("a PhaseSpectrum needs inner_km below outer_km and an index above 1")

    @classmethod
    def of_layer(cls, density: PowerLawSpectrum, rms_m3: float, thickness_km: float, freq_hz: float) -> Self:
        """Phase after a level layer of irregularities, for frequencies far above the plasma frequency.

        The irregularities are isotropic in the plane of propagation, as `IrregularityField` is in the magnetic equatorial plane, and the
        layer is much thicker than their outer scale. The spectrum of the column is then the cut of the plane spectrum at zero vertical
        wavenumber, times 2 pi and the thickness.

        Parameters
        ----------
        density : PowerLawSpectrum
            Spectrum of the density.
        rms_m3 : float
            Standard deviation of the density, m^-3.
        thickness_km : float
            Thickness of the layer.
        freq_hz : float
            Wave frequency.
        """
        _positive(rms_m3=rms_m3, thickness_km=thickness_km, freq_hz=freq_hz)
        shape = cls(1.0, density.outer_km, density.inner_km, density.index + 1.0)
        k0 = shape._ends[0]
        u, du = _panel(0.0, shape._top)
        k = k0 * np.sinh(u)
        plane = 2.0 * np.pi * np.sum(du * k0 * np.cosh(u) * k * shape._shape(k))
        column_km = np.sqrt(
            2.0 * np.pi * thickness_km * shape._area / plane
        )  # standard deviation of the column for a density of 1
        return cls(float(screen_phase_rad(rms_m3 * column_km * 1e3, freq_hz)), shape.outer_km, shape.inner_km, shape.index)

    @property
    def _ends(self) -> tuple[float, float]:
        return 2.0 * np.pi / self.outer_km, 2.0 * np.pi / self.inner_km

    @property
    def _top(self) -> float:
        """Where the spectrum ends, as ``asinh(wavenumber / k0)``."""
        return float(np.arcsinh(_INNER_REACH * self.outer_km / self.inner_km))

    def _shape(self, k: npt.NDArray[T]) -> npt.NDArray[T]:
        k0, ki = self._ends
        return np.asarray((k0**2 + k**2) ** (-0.5 * self.index) * np.exp(-((k / ki) ** 2)))

    @property
    def _area(self) -> float:
        """Integral of the shape over all wavenumbers."""
        u, du = _panel(0.0, self._top)
        k0 = self._ends[0]
        return float(2.0 * np.sum(du * k0 * np.cosh(u) * self._shape(k0 * np.sinh(u))))

    @property
    def strength(self) -> float:
        """``C`` in ``C |k|^-p``, which the spectrum follows between the two scales; rad^2 km^(1 - p)."""
        return self.rms_rad**2 / self._area

    def power(self, k_rad_km: npt.ArrayLike) -> FloatArray:
        """Two-sided spectrum at a wavenumber in rad/km, in rad^2 km; its integral over all wavenumbers is ``rms_rad**2``."""
        return np.asarray(self.strength * self._shape(np.asarray(k_rad_km, dtype=float)))

    def _filtered(self, a: float) -> float:
        """Integral over all wavenumbers of the spectrum times sin^2(a k^2).

        Up to the first maximum of a k^2 = pi/2 ... pi it is done as it stands. Beyond, sin^2 = (1 - cos)/2, and the part with the cosine is
        integrated along a line at 45 degrees in the complex plane, where it decays instead of oscillating.
        """
        k0 = self._ends[0]
        split = min(np.sqrt(np.pi / a), k0 * np.sinh(self._top))
        u, du = _panel(0.0, float(np.arcsinh(split / k0)))
        k = k0 * np.sinh(u)
        total = float(np.sum(du * k0 * np.cosh(u) * self._shape(k) * np.sin(a * k * k) ** 2))
        if np.arcsinh(split / k0) < self._top:
            u, du = _panel(float(np.arcsinh(split / k0)), self._top)
            total += 0.5 * float(np.sum(du * k0 * np.cosh(u) * self._shape(k0 * np.sinh(u))))
            slant = np.exp(0.25j * np.pi)
            r, dr = _panel(0.0, -np.log(_SMALLEST) / (2.0 * np.sqrt(2.0) * a * split))
            path = split + slant * r
            total -= 0.5 * float(np.real(slant * np.sum(dr * self._shape(path) * np.exp(2j * a * path**2))))
        return 2.0 * self.strength * total


def fresnel_scale_km(freq_hz: float, distance_km: float) -> float:
    """``sqrt(wavelength * distance)``. Weak scintillation is strongest for wavelengths of the pattern sqrt(2) times as long."""
    _positive(freq_hz=freq_hz, distance_km=distance_km)
    return float(np.sqrt(C_KM_S / freq_hz * distance_km))


def _turn(freq_hz: float, distance_km: float) -> float:
    """``z / 2k`` in km^2."""
    return distance_km * C_KM_S / (4.0 * np.pi * freq_hz)


def _checked(s4: float, params: ParameterSet | None) -> float:
    if s4 > (params or default_parameters()).number("scintillation.max_weak_s4"):
        warnings.warn(f"S4 = {s4:.2g} is not weak: the formula is off, and it does not saturate", ValidityWarning, stacklevel=3)
    return s4


def weak_scatter_s4(
    phase: PhaseSpectrum, freq_hz: float, distance_km: float, *, thickness_km: float = 0.0, params: ParameterSet | None = None
) -> float:
    """S4 of a plane wave behind weak irregularities, from the formula at the top of this module.

    Parameters
    ----------
    phase : PhaseSpectrum
        Spectrum of the whole phase, at this frequency.
    freq_hz : float
        Wave frequency.
    distance_km : float
        From the middle of the irregularities to the receiver. For a transmitter at the distance ``d1`` on the other side take
        ``d1 d2 / (d1 + d2)`` instead (from memory; not used elsewhere in the package).
    thickness_km : float
        0: a thin screen. Otherwise a level layer whose slabs add independently, each at its own distance.
    params : ParameterSet, optional
        ``scintillation.max_weak_s4``, above which a `ValidityWarning` is given.
    """
    _positive(freq_hz=freq_hz, distance_km=distance_km)
    if not 0 <= thickness_km <= 2.0 * distance_km:
        raise InputError("thickness_km must be from 0 to twice distance_km: the receiver is outside the layer")
    if thickness_km == 0:
        return _checked(2.0 * float(np.sqrt(phase._filtered(_turn(freq_hz, distance_km)))), params)
    part = [phase._filtered(_turn(freq_hz, distance_km + 0.5 * thickness_km * t)) for t in _LAYER_NODES]
    return _checked(2.0 * float(np.sqrt(0.5 * np.sum(_LAYER_WEIGHTS * part))), params)


def _bracket(p: float, b: float) -> float:
    r"""Integral of t^(s-1) exp(-b t) sin^2 t from 0 to infinity, s = (1 - p)/2: Gamma(s)/2 (b^-s - Re (b - 2i)^-s)."""
    s = 0.5 * (1.0 - p)
    return float(0.5 * gamma(s) * (b**-s - np.real((b - 2j) ** -s)))


def weak_scatter_s4_power_law(
    strength: float,
    index: float,
    freq_hz: float,
    distance_km: float,
    *,
    inner_km: float = 0.0,
    params: ParameterSet | None = None,
) -> float:
    r"""S4 behind a thin screen with the phase spectrum :math:`C |\kappa|^{-p} \exp(-\kappa^2/k_i^2)`, in closed form.

    With :math:`a = z/2k`, :math:`s = (1 - p)/2` and :math:`b = 1/(a k_i^2)`:

    .. math:: S_4^2 = 2\, C\, a^{-s}\, \Gamma(s) \left[ b^{-s} - \mathrm{Re}\,(b - 2i)^{-s} \right]

    There is no outer scale: the result holds when the outer scale is much larger than the Fresnel scale. S4 grows with the distance as
    :math:`z^{(p-1)/4}` when there is no inner scale.

    Parameters
    ----------
    strength : float
        ``C``, rad^2 km^(1 - p); `PhaseSpectrum.strength`.
    index : float
        ``p``, between 1 and 5.
    freq_hz, distance_km
        As in `weak_scatter_s4`.
    inner_km : float
        Inner scale; 0 for none.
    params : ParameterSet, optional
        As in `weak_scatter_s4`.
    """
    _positive(strength=strength, freq_hz=freq_hz, distance_km=distance_km)
    if not _LOW_INDEX < index < _HIGH_INDEX:
        raise InputError("index must be between 1 and 5: outside, S4 is set by the outer or the inner scale")
    if not 0 <= inner_km < np.inf:
        raise InputError("inner_km must not be negative")
    a = _turn(freq_hz, distance_km)
    b = (inner_km / (2.0 * np.pi)) ** 2 / a
    if abs(index - _POLE) < _NEAR_POLE:  # the two terms cancel and Gamma is infinite: go across on a straight line
        part = (index - _POLE) / _NEAR_POLE
        value = 0.5 * (1 - part) * _bracket(_POLE - _NEAR_POLE, b) + 0.5 * (1 + part) * _bracket(_POLE + _NEAR_POLE, b)
    else:
        value = _bracket(index, b)
    return _checked(2.0 * float(np.sqrt(strength * a ** (0.5 * (index - 1.0)) * value)), params)


__all__ = ["PhaseSpectrum", "fresnel_scale_km", "weak_scatter_s4", "weak_scatter_s4_power_law"]
