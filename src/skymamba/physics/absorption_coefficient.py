# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Loss of a wave per kilometre along its wave normal."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S, NP_TO_DB
from ..contracts import FloatArray, Mode
from ._ratios import frequency, from_plasma

_FIELD_SIGN = {Mode.ISOTROPIC: 0.0, Mode.O: 1.0, Mode.X: -1.0}


def db_per_km(freq_hz: npt.ArrayLike, n: npt.ArrayLike) -> FloatArray:
    """Absorption in dB/km of a wave with complex refractive index ``n``: 8.686 (omega/c) abs(Im n).

    Beyond a reflection point ``n`` is imaginary without any collisions. The result there is the decay of an evanescent field, not a loss.
    """
    return np.asarray(NP_TO_DB * 2.0 * np.pi * frequency(freq_hz) / C_KM_S * np.abs(np.imag(n)))


def non_deviative_db_per_km(
    freq_hz: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    nu_hz: npt.ArrayLike,
    *,
    mode: Mode = Mode.ISOTROPIC,
    b_t: npt.ArrayLike = 0.0,
    theta_deg: npt.ArrayLike = 0.0,
) -> FloatArray:
    """Absorption in dB/km in the non-deviative approximation, for comparison with the full index.

    The first-order expansion of the Appleton-Hartree equation in X for quasi-longitudinal waves (Davies 1990, Ionospheric Radio, ch. 7):
    8.686 (omega/2c) X Z / (Z^2 + (1 +- Y abs(cos theta))^2), plus for O and minus for X. It takes Re(n) = 1, so it is too small by the
    factor Re(n) near reflection, and it does not hold across the field. ``nu_hz`` is the Appleton-Hartree collision frequency.
    """
    r = from_plasma(freq_hz, ne_m3, b_t, theta_deg, nu_hz=nu_hz)
    q = 1.0 + _FIELD_SIGN[Mode(mode)] * r.y * np.abs(r.cos)
    with np.errstate(invalid="ignore", divide="ignore"):
        half_loss = np.where(r.z == 0, 0.0, 0.5 * r.x * r.z / (r.z**2 + q**2))
    return db_per_km(freq_hz, 1j * half_loss)


__all__ = ["db_per_km", "non_deviative_db_per_km"]
