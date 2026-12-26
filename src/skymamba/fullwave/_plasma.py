# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Response of cold electrons to a wave, from their equation of motion m dv/dt = -e (E + v x B) - m nu v."""

from __future__ import annotations

import numpy as np

from ..constants import ME_KG, QE_C
from ..contracts import ComplexArray, FloatArray
from ..units import plasma_frequency_hz


def cross_matrix(b: FloatArray) -> FloatArray:
    """Matrix K with ``K v = v x b``, for vectors ``S + (3,)``."""
    k = np.zeros((*b.shape, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = b[..., 2], -b[..., 1], b[..., 0]
    return np.asarray(k - np.swapaxes(k, -1, -2))


def permittivity(freq_hz: float, ne_m3: FloatArray, nu_hz: FloatArray, b_t: FloatArray) -> ComplexArray:
    """Relative permittivity ``S + (3, 3)`` for exp(+i omega t), in the axes of ``b_t``.

    With X = (fp/f)^2, U = 1 - i nu/omega and Y = e B/(m omega) as a vector, the equation of motion gives eps = 1 - X M^-1 with
    M v = U v - i v x Y, and M^-1 = (U^2 + i U K - Y Y^T)/(U (U^2 - Y^2)), where K v = v x Y.
    """
    w = 2.0 * np.pi * freq_hz
    x = (plasma_frequency_hz(ne_m3) / freq_hz) ** 2
    u = np.asarray(1.0 - 1j * nu_hz / w)[..., None, None]
    y = QE_C * b_t / (ME_KG * w)
    y2 = np.sum(y * y, axis=-1)[..., None, None]
    outer = y[..., :, None] * y[..., None, :]
    top = u * u * np.eye(3) + 1j * u * cross_matrix(y) - outer
    return np.asarray(np.eye(3) - x[..., None, None] * top / (u * (u * u - y2)), dtype=np.complex128)


def isotropic_permittivity(freq_hz: float, ne_m3: FloatArray, nu_hz: FloatArray) -> ComplexArray:
    """Relative permittivity 1 - X/U without a magnetic field."""
    x = (plasma_frequency_hz(ne_m3) / freq_hz) ** 2
    return np.asarray(1.0 - x / (1.0 - 1j * nu_hz / (2.0 * np.pi * freq_hz)), dtype=np.complex128)
