# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption term of Recommendation ITU-R P.533: a fit to measurements, to compare a calculation with, not a truth."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray
from ..errors import InputError
from ..physics._ratios import frequency, non_negative

_CHI_SCALE, _CHI_MAX_DEG, _F_MIN = 0.881, 102.0, 0.02  # P.533-7 eq. 19 and P.533-14 eq. 21
_R12_SLOPE = 0.0067
_RIGHT_ANGLE_DEG = 90.0


def _zenith_factor(chi_deg: npt.ArrayLike, exponent: npt.ArrayLike) -> FloatArray:
    """F(chi) = cos(0.881 chi)^p, at least 0.02."""
    (chi,) = non_negative(chi_deg=chi_deg)
    c = np.maximum(np.cos(np.radians(_CHI_SCALE * np.minimum(chi, _CHI_MAX_DEG))), 0.0)
    return np.asarray(np.maximum(c ** np.asarray(exponent, dtype=float), _F_MIN))


def itu_p533_absorption_db(
    freq_hz: npt.ArrayLike,
    *,
    at_noon: npt.ArrayLike,
    longitudinal_gyrofrequency_hz: npt.ArrayLike,
    chi_deg: npt.ArrayLike,
    chi_noon_deg: npt.ArrayLike,
    diurnal_exponent: npt.ArrayLike,
    penetration_factor: npt.ArrayLike = 1.0,
    r12: npt.ArrayLike = 0.0,
    incidence_deg: npt.ArrayLike = 0.0,
) -> FloatArray:
    """Monthly median loss, dB, of one hop (up and down) of the ordinary wave: Rec. ITU-R P.533-7, equation 18.

    (1 + 0.0067 R12) sec(i) AT_noon F(chi)/F(chi_noon) phi_n / (f + fL)^2, frequencies in MHz, F(chi) = cos(0.881 chi)^p or 0.02 if larger.

    Three inputs are curves in the Recommendation, to be read there: they are not digitised here.

    **Editions differ by a factor of two.** P.533-7 (2001) takes the mean over the control points and multiplies by the number of hops.
    P.533-14 (2019), equation 20, prints a sum over two penetration points per hop, with the same figure of AT_noon, so read
    literally it gives twice as much. CCIR Report 252-2, where the method comes from, defines AT as the loss of a whole hop (equations
    38 to 43). That is the version here, and what the program of ITU-R Study Group 3 does (ITU-R-HF, MedianSkywaveFieldStrengthShort.c): the
    mean over the penetration points, times the number of hops.

    Parameters
    ----------
    freq_hz
        Wave frequency.
    at_noon
        Absorption factor at noon for R12 = 0, from Fig. 1 (latitude and month): 120 to 360, in dB MHz^2.
    longitudinal_gyrofrequency_hz
        Gyrofrequency times the sine of the magnetic dip, at 100 km.
    chi_deg, chi_noon_deg
        Solar zenith angle, now and at local noon.
    diurnal_exponent
        p, from Fig. 3 (modified dip and month).
    penetration_factor
        phi_n, from Fig. 2 as a function of f cos(i) / foE. It is 1 far above foE (1.03 at 2.2 foE).
    r12
        Twelve-month running mean of the sunspot number.
    incidence_deg
        Angle of incidence at 110 km.
    """
    f = frequency(freq_hz) / 1e6
    at, fl, phi, spots, i = non_negative(
        at_noon=at_noon,
        longitudinal_gyrofrequency_hz=longitudinal_gyrofrequency_hz,
        penetration_factor=penetration_factor,
        r12=r12,
        incidence_deg=incidence_deg,
    )
    if (i >= _RIGHT_ANGLE_DEG).any():
        raise InputError("incidence_deg must be below 90")
    sun = _zenith_factor(chi_deg, diurnal_exponent) / _zenith_factor(chi_noon_deg, diurnal_exponent)
    return np.asarray((1.0 + _R12_SLOPE * spots) / np.cos(np.radians(i)) * at * sun * phi / (f + fl / 1e6) ** 2)


__all__ = ["itu_p533_absorption_db"]
