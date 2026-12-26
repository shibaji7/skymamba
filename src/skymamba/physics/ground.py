# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Reflection of the O and X waves by the ground: how much of each leaves as O, and how much as X.

An O or X ray that is reflected by the ground is a radio wave in air, and its electric field turns in an ellipse. The ground reflects the
part of it that is level and the part in the plane of incidence differently (Fresnel). What leaves is in general neither O nor X, but the
sum of both: each goes its own way in the ionosphere above.

**Which ellipse.** Going down, a wave keeps the polarisation of its mode as long as there is plasma to keep it so, and that of the lowest
plasma (the limiting polarisation) from there to the ground. It is taken from `skymamba.physics.appleton_hartree.polarisation` for a
density towards zero, without collisions. The two ellipses of one direction are then orthogonal, so the powers of O and X add up to the
power that the ground reflects.

**Why low waves change.** Steep waves over a good conductor stay what they are: the field goes on turning the same way in space, which for
electrons is the same sense before and after. Waves lower than the magnetic field, along the magnetic meridian, go along the field (or
against it) before and after. The mirror image of a turning field turns the other way, and O becomes X.

With exp(+i omega t), the relative permittivity ``eps = eps_r - i sigma / (omega eps_0)`` and the elevation e, the coefficients are

.. math::
    R_\perp = \frac{\sin e - q}{\sin e + q}, \qquad R_\parallel = \frac{\epsilon \sin e - q}{\epsilon \sin e + q}, \qquad
    q = \sqrt{\epsilon - \cos^2 e}

for the level electric field and the level magnetic field (Budden 1985, The Propagation of Radio Waves, chapter 7).

**Left out.** The ground is smooth and the same everywhere where the wave comes down. Hills and waves on the sea scatter a part, and turn
the plane of reflection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import EPS0_F_M
from ..contracts import ComplexArray, FloatArray, Mode
from ..errors import InputError
from ..parameters import ParameterSet, default_parameters
from .appleton_hartree import polarisation

KINDS = ("sea", "wet", "medium_dry", "very_dry")
"""Grounds with values in the section ``[ground]`` of ``defaults/physics.toml``."""


@dataclass(frozen=True)
class Ground:
    """Electrical properties of the ground."""

    eps_r: float
    """Relative permittivity."""
    sigma_s_m: float
    """Conductivity, S/m."""

    def __post_init__(self) -> None:
        if not (np.isfinite(self.eps_r) and self.eps_r >= 1 and np.isfinite(self.sigma_s_m) and self.sigma_s_m >= 0):
            raise InputError(f"a ground needs eps_r of at least 1 and sigma_s_m of at least 0, got {self}")

    @classmethod
    def of(cls, kind: Ground | str, params: ParameterSet | None = None) -> Ground:
        """The ground with this name, one of `KINDS`; a `Ground` is given back as it is."""
        if isinstance(kind, Ground):
            return kind
        if kind not in KINDS:
            raise InputError(f"ground must be a Ground or one of {', '.join(KINDS)}, got {kind!r}")
        p = default_parameters() if params is None else params
        return cls(p.number(f"ground.{kind}_eps_r"), p.number(f"ground.{kind}_sigma_s_m"))


def fresnel(freq_hz: npt.ArrayLike, elevation_deg: npt.ArrayLike, ground: Ground) -> tuple[ComplexArray, ComplexArray]:
    """Reflection coefficients for a level electric field, and for a level magnetic field (top of the module)."""
    omega = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
    e = np.radians(np.asarray(elevation_deg, dtype=float))
    eps = ground.eps_r - 1j * ground.sigma_s_m / (omega * EPS0_F_M)
    q = np.sqrt(eps - np.cos(e) ** 2)
    return np.asarray((np.sin(e) - q) / (np.sin(e) + q)), np.asarray((eps * np.sin(e) - q) / (eps * np.sin(e) + q))


def _unit(v: FloatArray) -> FloatArray:
    return np.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True))


def wave_field(freq_hz: float, normal: npt.ArrayLike, b_t: npt.ArrayLike, mode: Mode) -> ComplexArray:
    """Electric field of the O or the X wave in thin plasma, as a complex vector of length 1 for exp(+i omega t).

    Parameters
    ----------
    freq_hz
        Wave frequency.
    normal
        Unit vector along which the wave goes, in any right-handed axes.
    b_t
        Magnetic field in the same axes, tesla; not zero.
    mode
        ``Mode.O`` or ``Mode.X``.
    """
    k, b = _unit(np.asarray(normal, dtype=float)), np.asarray(b_t, dtype=float)
    strength = float(np.linalg.norm(b))
    if not (np.isfinite(strength) and strength > 0):
        raise InputError("the polarisation of O and X needs a magnetic field that is not zero")
    along = float(k @ b) / strength
    second = np.cross(b / strength, k)
    size = float(np.linalg.norm(second))
    if size < 1e-12:  # noqa: PLR2004 - along the field any pair of axes will do
        second = np.cross(k, np.eye(3)[int(np.argmin(np.abs(k)))])
        size = float(np.linalg.norm(second))
    second = second / size
    first = np.cross(second, k)
    theta = float(np.degrees(np.arccos(np.clip(along, -1.0, 1.0))))
    rho = complex(polarisation(freq_hz, 0.0, mode=mode, b_t=strength, theta_deg=theta))
    field = first + rho * second if np.isfinite(rho) else second.astype(np.complex128)
    return np.asarray(field / np.linalg.norm(field))


def reflected_share(
    freq_hz: float,
    down: npt.ArrayLike,
    up: npt.ArrayLike,
    ground: Ground,
    *,
    b_down_t: npt.ArrayLike,
    b_up_t: npt.ArrayLike,
    arrives: Mode,
    leaves: Mode,
) -> float:
    """Part of the power of a wave that comes down which the ground sends up as one of the two waves.

    Parameters
    ----------
    freq_hz
        Wave frequency.
    down
        Unit vector (3) along which the wave arrives, in any right-handed axes.
    up
        Unit vector (3) that points straight up there, in the same axes.
    ground
        What reflects.
    b_down_t, b_up_t
        Magnetic field, tesla, where the wave leaves the plasma on its way down, and where the reflected one enters it again.
    arrives, leaves
        The wave that comes down, and the one asked for that goes up.

    Returns
    -------
    float
        Between 0 and 1. For the two waves that leave, the sum is what the ground does not take.
    """
    k, z = _unit(np.asarray(down, dtype=float)), _unit(np.asarray(up, dtype=float))
    climb = -float(k @ z)
    if climb <= 0:
        raise InputError("the wave does not come down")
    back = k + 2.0 * climb * z
    level = np.cross(k, z)
    size = float(np.linalg.norm(level))
    # straight down every plane is the plane of incidence
    level = level / size if size > 1e-12 else _unit(np.cross(z, np.eye(3)[int(np.argmin(np.abs(z)))]))  # noqa: PLR2004
    across, within = fresnel(freq_hz, float(np.degrees(np.arcsin(min(climb, 1.0)))), ground)
    field = wave_field(freq_hz, k, b_down_t, arrives)
    sent = across * (level @ field) * level + within * (np.cross(level, k) @ field) * np.cross(level, back)
    return float(np.abs(np.vdot(wave_field(freq_hz, back, b_up_t, leaves), sent)) ** 2)


__all__ = ["KINDS", "Ground", "fresnel", "reflected_share", "wave_field"]
