# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Phase that the ionosphere adds to a wave that goes straight up through it.

.. math:: \Phi = \frac{\omega}{c} \int_0^{h_1} \left(\mathrm{Re}\, n(h) - 1\right) dh

n is the same complex index as in `skymamba.absorption.vertical`, so collisions are included. They matter where nu is not small against
abs(omega +- omega_B): in the D region they make the phase smaller. h1 is ``top_km``. The result is negative where the phase runs ahead of
that in empty space (Re n < 1), which is the usual case; an X wave below the gyrofrequency has Re n > 1.

A wave that is reflected below ``top_km`` gets NaN: its phase also depends on what happens at the turning point, which this integral does
not contain.
"""

from __future__ import annotations

from warnings import warn

import numpy as np
import numpy.typing as npt

from ..constants import C_KM_S
from ..contracts import FloatArray, Medium, Mode
from ..errors import AccuracyWarning
from ..parameters import ParameterSet, default_parameters
from ._loss import Model, NeutralShare, Plasma, root
from ._quadrature import IntArray, integrate
from .vertical import (
    _PANEL_PER_SCALE,
    _Column,
    _heights,
    _reflection_km,
    _refuse_gyroresonance,
    _Settings,
    checked_place,
    frequencies,
)


def vertical_excess_phase(
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode,
    top_km: float,
    model: Model = "appleton_hartree",
    neutral_share: NeutralShare | None = None,
    two_way: bool = False,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> FloatArray:
    """Phase in radians, minus that over the same distance in empty space, from the ground to ``top_km``, for each frequency.

    Negative: the phase runs ahead. NaN for a wave that is reflected below ``top_km``, meets its gyroresonance, or leaves the medium.
    ``two_way`` multiplies by two, for a wave that is sent back from above. The other parameters are those of
    `skymamba.absorption.vertical.vertical_absorption`.
    """
    p = params or default_parameters()
    f, cfg = frequencies(freqs_hz), _Settings.read(p, top_km)
    site = np.full(f.size, float(lat_deg)), np.full(f.size, float(lon_deg))
    checked_place(*site, time_s)
    c = _Column(medium, Plasma.checked(mode, model, neutral_share, p), f, site, time_s)
    reflection, end = _reflection_km(c, cfg)
    end = _refuse_gyroresonance(c, end, cfg)
    ok = np.flatnonzero(np.isfinite(end) & np.isnan(reflection))
    out = np.full(f.size, np.nan)
    if not ok.size:
        return out
    edges = _heights(medium, cfg.top_km, cfg.panel_km, _PANEL_PER_SCALE)
    owner = np.repeat(np.arange(ok.size), edges.size - 1)
    wavenumber = 2.0 * np.pi * f / C_KM_S

    def rate(alt_km: FloatArray, panel: IntArray) -> FloatArray:
        column = ok[owner[panel]]
        more = wavenumber[column][:, None] * (root(c.index_squared(column, alt_km)).real - 1.0)
        return np.stack([np.abs(more), more], axis=-1)  # the first sets the size to which the tolerance refers

    panels, converged = integrate(rate, np.tile(edges[:-1], ok.size), np.tile(edges[1:], ok.size), owner, cfg.tol, checked=2)
    if not converged:
        warn("a phase integral did not reach absorption.rel_tol", AccuracyWarning, stacklevel=2)
    out[ok] = (2.0 if two_way else 1.0) * np.bincount(owner, panels[:, 1], ok.size)
    return out


__all__ = ["vertical_excess_phase"]
