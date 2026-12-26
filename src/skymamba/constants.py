# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Physical constants, each with its source.

The numbers come from `scipy.constants` (CODATA), not from a table typed here.
"""

from __future__ import annotations

from typing import Final

from scipy import constants as _codata

C_M_S: Final[float] = _codata.c
"""Speed of light in vacuum, m/s (exact, SI)."""

C_KM_S: Final[float] = _codata.c / 1.0e3
"""Speed of light in vacuum, km/s."""

QE_C: Final[float] = _codata.e
"""Elementary charge, C (exact, SI)."""

ME_KG: Final[float] = _codata.m_e
"""Electron mass, kg (CODATA)."""

EPS0_F_M: Final[float] = _codata.epsilon_0
"""Vacuum permittivity, F/m (CODATA)."""

MU0_H_M: Final[float] = _codata.mu_0
"""Vacuum permeability, H/m (CODATA)."""

KB_J_K: Final[float] = _codata.k
"""Boltzmann constant, J/K (exact, SI)."""

RE_KM: Final[float] = 6371.0
"""Mean Earth radius, km: the package uses a spherical Earth (mean radius R1 of GRS80 is 6371.0088 km, rounded here)."""

NP_TO_DB: Final[float] = 8.685889638065035
"""Decibels per neper of field amplitude, 20 log10(e)."""
