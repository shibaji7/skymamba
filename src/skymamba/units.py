# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Conversions between the units used in ionospheric work. Every name says what goes in and what comes out."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import numpy.typing as npt

from .constants import C_KM_S, EPS0_F_M, ME_KG, QE_C

T = TypeVar("T", float, npt.NDArray[np.float64])

_FP2_PER_NE = QE_C**2 / (4.0 * np.pi**2 * EPS0_F_M * ME_KG)  # Hz^2 m^3


def per_cm3_to_per_m3(density_cm3: T) -> T:
    """Number density from cm^-3 to m^-3."""
    return density_cm3 * 1.0e6


def per_m3_to_per_cm3(density_m3: T) -> T:
    """Number density from m^-3 to cm^-3."""
    return density_m3 * 1.0e-6


def plasma_frequency_hz(ne_m3: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Plasma frequency in Hz of an electron density in m^-3 (about 8.98 sqrt(ne))."""
    return np.asarray(np.sqrt(_FP2_PER_NE * np.asarray(ne_m3, dtype=float)))


def density_from_plasma_frequency_m3(fp_hz: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Electron density in m^-3 whose plasma frequency is ``fp_hz``."""
    return np.asarray(np.asarray(fp_hz, dtype=float) ** 2 / _FP2_PER_NE)


def gyrofrequency_hz(b_t: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Electron gyrofrequency in Hz of a magnetic field strength in tesla (positive)."""
    return np.asarray(QE_C * np.abs(np.asarray(b_t, dtype=float)) / (2.0 * np.pi * ME_KG))


def wavelength_km(freq_hz: float) -> float:
    """Free-space wavelength in km."""
    return C_KM_S / freq_hz


__all__ = [
    "density_from_plasma_frequency_m3",
    "gyrofrequency_hz",
    "per_cm3_to_per_m3",
    "per_m3_to_per_cm3",
    "plasma_frequency_hz",
    "wavelength_km",
]
