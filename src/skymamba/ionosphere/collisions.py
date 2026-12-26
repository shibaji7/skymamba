# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Electron collision rates on a model grid, from its neutral densities and temperatures.

The formulas are not here: the caller passes them, normally ``skymamba.physics.collision.electron_neutral_hz`` and
``electron_ion_hz``. This module only hands over the right arrays and refuses to go on when one is missing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..contracts import FloatArray
from ..errors import InputError, MissingInputError
from ..parameters import ParameterSet
from .models.common import NEUTRALS, ModelGrid

ElectronNeutral = Callable[..., FloatArray]
"""``f(te_k, *, n2_m3, o2_m3, o_m3, he_m3, h_m3, params)``, in s^-1."""
ElectronIon = Callable[..., FloatArray]
"""``f(ni_m3, te_k, *, params)``, in s^-1."""

_HELP = "fill it with skymamba.ionosphere.models.msis.add_msis"


def collision_rate_hz(
    grid: ModelGrid,
    electron_neutral_hz: ElectronNeutral,
    electron_ion_hz: ElectronIon | None = None,
    *,
    params: ParameterSet | None = None,
) -> FloatArray:
    """Collision rate of electrons with neutrals, plus that with ions if a function for it is given, on the grid of ``grid``.

    The electron temperature is that of the model; where the model has none, the neutral temperature is used, which is right below about
    120 km and too low above it. A gas the model does not have counts as zero, but N2 and O2 must be there. The ion density equals the
    electron density.
    """
    te_k = _electron_temperature(grid)
    missing = [n for n in ("n2_m3", "o2_m3") if n not in grid.neutrals]
    if missing:
        raise MissingInputError(f"the {grid.source} grid has no {', '.join(missing)}: {_HELP}")
    zero = np.zeros(te_k.shape)
    gases = {n: grid.neutrals.get(n, zero) for n in NEUTRALS}
    if any(np.isnan(a).any() for a in (te_k, *gases.values())):
        raise MissingInputError(f"temperature or neutral densities of the {grid.source} grid hold NaN: {_HELP}")
    nu = np.array(electron_neutral_hz(te_k, **gases, params=params), dtype=float)
    if electron_ion_hz is not None:
        nu += electron_ion_hz(grid.ne_m3, te_k, params=params)
    if nu.shape != grid.ne_m3.shape:
        raise InputError(f"the collision function returned shape {nu.shape}, expected {grid.ne_m3.shape}")
    return nu


def _electron_temperature(grid: ModelGrid) -> FloatArray:
    if grid.te_k is not None:
        return grid.te_k if grid.tn_k is None else np.where(np.isnan(grid.te_k), grid.tn_k, grid.te_k)
    if grid.tn_k is None:
        raise MissingInputError(f"the {grid.source} grid has no temperature: {_HELP}")
    return grid.tn_k


def with_collisions(
    grid: ModelGrid,
    electron_neutral_hz: ElectronNeutral,
    electron_ion_hz: ElectronIon | None = None,
    *,
    params: ParameterSet | None = None,
) -> ModelGrid:
    """Return the grid with ``nu_hz`` filled in by `collision_rate_hz`."""
    return replace(grid, nu_hz=collision_rate_hz(grid, electron_neutral_hz, electron_ion_hz, params=params))


__all__ = ["collision_rate_hz", "with_collisions"]
