# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""From a pattern in space to a series in time, by frozen flow.

Assumption: the irregularities keep their shape and all move with one velocity; transmitter and receiver do not move. The pattern on the
ground then moves with the irregularities, without changing. Irregularities that decay or grow, or a drift that changes with height, make
the real decorrelation time shorter than the one found here.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..contracts import ComplexArray, FloatArray
from ..errors import GridError, InputError

_UNIFORM = 1.0e-6  # largest relative difference between spacings
_MIN_COSINE = 0.1


def frozen_flow(x_m: npt.ArrayLike, field: npt.ArrayLike, speed_m_s: float) -> tuple[FloatArray, ComplexArray]:
    """Time series seen by a receiver at rest while the pattern moves past it.

    Parameters
    ----------
    x_m : array_like
        Equally spaced, increasing positions, m.
    field : array_like
        Complex field there.
    speed_m_s : float
        Speed of the pattern along x, positive towards larger x. The receiver at ``x0`` sees ``field(x0 - speed * t)``: for a positive
        speed the end of the pattern comes first.

    Returns
    -------
    tuple of arrays
        Times in s, from 0 with the step ``dx / |speed|``, and the field at each.
    """
    x, u = np.asarray(x_m, dtype=float), np.asarray(field, dtype=np.complex128)
    if x.ndim != 1 or x.shape != u.shape or x.size < 2:  # noqa: PLR2004
        raise InputError("x_m and field must be one-dimensional, of the same length, with at least two points")
    dx = np.diff(x)
    if not (dx.min() > 0 and dx.max() - dx.min() <= _UNIFORM * dx.mean()):  # also refuses NaN
        raise GridError("x_m must be increasing with equal spacing")
    if speed_m_s == 0 or not np.isfinite(speed_m_s):
        raise InputError("speed_m_s must be finite and not zero: a pattern at rest gives no time series")
    return np.arange(x.size) * float(dx.mean()) / abs(speed_m_s), u[::-1].copy() if speed_m_s > 0 else u.copy()


def trace_speed_m_s(drift_m_s: float, drift_azimuth_deg: float, plane_azimuth_deg: float) -> float:
    """Speed along a vertical plane of field-aligned irregularities that drift across the magnetic field.

    The irregularities are long along the field, so the cut through them moves faster than they do: ``drift / cos(angle)``, not
    ``drift * cos(angle)``. This holds where the field is close to horizontal, and the angle is that between the plane and the drift.

    Parameters
    ----------
    drift_m_s : float
        Drift, for example ``drift_m_s`` of a structure, which is positive to the magnetic east.
    drift_azimuth_deg : float
        Its azimuth: 90 plus the declination for the magnetic east.
    plane_azimuth_deg : float
        Azimuth of the plane, the direction of positive x.
    """
    cosine = float(np.cos(np.radians(plane_azimuth_deg - drift_azimuth_deg)))
    if not abs(cosine) >= _MIN_COSINE:
        raise InputError(
            "the plane is nearly along the magnetic field: a drift across the field does not move the pattern along it"
        )
    return drift_m_s / cosine


__all__ = ["frozen_flow", "trace_speed_m_s"]
