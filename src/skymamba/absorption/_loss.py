# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Which collision frequency goes into which index: the bookkeeping shared by every absorption calculation.

`MediumState.nu_hz` is the momentum-transfer frequency nu, the sum of a part with neutrals and a part with ions
(`skymamba.physics.collision`).

``"appleton_hartree"``
    takes nu as it is. It holds for collisions with ions, and for collisions with neutrals where nu is much smaller than
    abs(omega +- omega_B). In the D region it gives too much absorption, by the amounts listed in `skymamba.physics.collision`.
``"sen_wyller"``
    is made for neutrals, whose collision rate grows with the energy of the electron. It takes nu_m = 2/5 nu. This function does the
    conversion; never put nu_m in a medium.

The Sen-Wyller index does not hold for collisions with ions. ``neutral_share`` s, from 0 to 1, says which part of nu is with neutrals:

.. math:: n^2 = s\, n^2_{SW}(\nu_m = \tfrac25 \nu) + (1 - s)\, n^2_{AH}(\nu)

This is exact for s = 1 and s = 0. Where nu is much smaller than abs(omega +- omega_B) the two indices are equal, and s has no effect.
That is why the default s = 1 is safe: collisions with ions are the larger part only above about 150 km, where nu is below 1e4 s^-1. At
3 MHz the share then changes the absorption by about 1e-5 of itself (``tests/physics/test_absorption_collisions.py``). A share
matters only for heavy ion collisions close to the gyrofrequency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S, NP_TO_DB
from ..contracts import ComplexArray, FloatArray, MediumState, Mode
from ..errors import InputError, MissingInputError
from ..parameters import ParameterSet
from ..physics import appleton_hartree, sen_wyller
from ..physics.collision import mono_energetic_from_momentum_transfer_hz

Model = Literal["appleton_hartree", "sen_wyller"]
NeutralShare = float | Callable[[FloatArray, FloatArray, FloatArray], npt.ArrayLike]
"""Part of the collision frequency that is with neutrals, 0 to 1: a number, or a function of latitude, longitude (deg) and height (km)."""
Position = tuple[FloatArray, FloatArray, FloatArray]


def db_per_km_and_index(freq_hz: npt.ArrayLike) -> FloatArray:
    """Decibels per km for Im(n) = 1: 8.686 omega/c."""
    return np.asarray(NP_TO_DB * 2.0 * np.pi * np.asarray(freq_hz, dtype=float) / C_KM_S)


def angle_to_field_deg(direction: FloatArray, b_t: FloatArray) -> FloatArray:
    """Angle between two vectors, 0 to 180 degrees, accurate at both ends; 0 for a zero vector."""
    across = np.linalg.norm(np.cross(direction, b_t), axis=-1)
    return np.asarray(np.minimum(np.degrees(np.arctan2(across, np.sum(direction * b_t, axis=-1))), 180.0))


@dataclass(frozen=True)
class Plasma:
    """Mode, collision model and neutral share, checked once and used at every point."""

    mode: Mode
    model: Model
    neutral_share: NeutralShare

    @classmethod
    def checked(cls, mode: Mode, model: Model, neutral_share: NeutralShare | None, params: ParameterSet) -> Plasma:
        """Refuse an unknown model, and a share where it would have no effect."""
        if model not in get_args(Model):
            raise InputError(f"model must be one of {', '.join(get_args(Model))}, got {model!r}")
        if neutral_share is None:
            return cls(Mode(mode), model, params.number("absorption.neutral_share"))
        if model != "sen_wyller":
            raise InputError("neutral_share has no effect in the Appleton-Hartree index: leave it out, or use model='sen_wyller'")
        return cls(Mode(mode), model, neutral_share)

    def share(self, at: Position) -> FloatArray:
        """Neutral share at the points."""
        s = self.neutral_share(*at) if callable(self.neutral_share) else self.neutral_share
        out = np.broadcast_to(np.asarray(s, dtype=float), at[2].shape)
        if not ((out >= 0) & (out <= 1)).all():
            raise InputError("neutral_share must be between 0 and 1 everywhere")
        return out

    def field(self, state: MediumState, direction: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Strength of the magnetic field and its angle to ``direction``; zeros for the isotropic wave."""
        if self.mode is Mode.ISOTROPIC:
            return np.zeros(state.ne_m3.shape), np.zeros(state.ne_m3.shape)
        if state.b_t is None:
            raise MissingInputError(f"the {self.mode} mode needs the magnetic field, and the medium has none (b_t)")
        return np.linalg.norm(state.b_t, axis=-1), angle_to_field_deg(direction, state.b_t)

    def index_squared(self, freq_hz: FloatArray, state: MediumState, direction: FloatArray, at: Position) -> ComplexArray:
        """Complex n^2 at the points; NaN outside the medium."""
        if state.nu_hz is None:
            raise MissingInputError("absorption needs collision frequencies, and the medium has none (nu_hz)")
        with np.errstate(invalid="ignore"):
            if (np.isposinf(state.ne_m3) | (np.isposinf(state.nu_hz) & (state.ne_m3 > 0))).any():
                raise InputError("the medium has an infinite density or collision frequency")
        b, theta = self.field(state, direction)
        share = self.share(at) if self.model == "sen_wyller" else np.zeros(())
        out: ComplexArray = np.zeros(state.ne_m3.shape, dtype=np.complex128)
        if (share > 0).any():
            nu_m = mono_energetic_from_momentum_transfer_hz(state.nu_hz)
            neutral = sen_wyller.refractive_index_squared(
                freq_hz, state.ne_m3, mode=self.mode, nu_m_hz=nu_m, b_t=b, theta_deg=theta
            )
            out = np.asarray(share * neutral)
        if (share < 1).any():
            nu = state.nu_hz
            ions = appleton_hartree.refractive_index_squared(
                freq_hz, state.ne_m3, mode=self.mode, nu_hz=nu, b_t=b, theta_deg=theta
            )
            out = np.asarray(out + (1.0 - share) * ions)
        return out


def root(n2: ComplexArray) -> ComplexArray:
    """Index with Re(n) >= 0 and Im(n) <= 0."""
    n = np.sqrt(n2)
    return np.asarray(np.abs(n.real) - 1j * np.abs(n.imag))
