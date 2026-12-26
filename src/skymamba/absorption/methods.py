# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption of one column by four usual combinations of refractive index and collision frequency, side by side.

They are those of Chakraborty, Baker and Fiori (2021, Radio Science 56, e2021RS007285), who compared them with riometers during flares:

====================  ===============================================================================================
Name                  Index and collision frequency
====================  ===============================================================================================
``ah_schunk_nagy``    Appleton-Hartree with the rates of Schunk and Nagy: electrons with neutrals, and with ions
``ah_5_2``            Appleton-Hartree with 5/2 nu_m, the limit for few collisions (Chapman-Cowling integral)
``ah_3_2``            Appleton-Hartree with 3/2 nu_m, the limit for many collisions (Maxwell-Boltzmann average)
``sen_wyller``        Sen-Wyller with nu_m
====================  ===============================================================================================

nu_m is `skymamba.physics.collision.mono_energetic_from_density_hz`. For one nu_m, ``sen_wyller`` is the general case, and ``ah_5_2`` and
``ah_3_2`` are its two limits. Their spread shows how much the choice matters, not how large the error of the ionosphere is. All four are
computed here for the same mode and in the same magnetic field.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Mode
from ..errors import MissingInputError
from ..ionosphere.medium import FieldModel, ProfileMedium
from ..parameters import ParameterSet, default_parameters
from ..physics.collision import electron_ion_hz, electron_neutral_hz, mono_energetic_from_density_hz
from ._loss import Model
from .phase import vertical_excess_phase
from .vertical import vertical_absorption

METHODS = ("ah_schunk_nagy", "ah_5_2", "ah_3_2", "sen_wyller")


@dataclass(frozen=True)
class MethodComparison:
    """Result of `compare_methods`: for each name in `METHODS` an array with one value per frequency."""

    freq_hz: FloatArray
    absorption_db: Mapping[str, FloatArray]
    """Positive decibels."""
    excess_phase_rad: Mapping[str, FloatArray]
    """Negative where the phase runs ahead of that in empty space; NaN for a wave that is reflected below ``top_km``."""
    mode: Mode
    two_way: bool
    meta: Mapping[str, Any] = field(default_factory=dict)


def compare_methods(
    freqs_hz: npt.ArrayLike,
    *,
    alt_km: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    te_k: npt.ArrayLike,
    neutrals: Mapping[str, npt.ArrayLike],
    mode: Mode,
    b_enu_t: npt.ArrayLike | FieldModel | None = None,
    lat_deg: float = 0.0,
    lon_deg: float = 0.0,
    top_km: float | None = None,
    two_way: bool = False,
    params: ParameterSet | None = None,
) -> MethodComparison:
    """Absorption and excess phase of a wave that goes straight up through one column, by the four methods of the module.

    Parameters
    ----------
    freqs_hz
        Wave frequencies.
    alt_km, ne_m3, te_k
        Levels, electron density and electron temperature. Below the lowest level the density fades out over one step.
    neutrals
        Densities of the neutral gases at the levels, m^-3: ``n2_m3`` and ``o2_m3``, and if you have them ``o_m3``, ``he_m3`` and
        ``h_m3``, as in ``msis_atmosphere(...).densities_m3``. Their sum is the density of the air for nu_m; argon, which is not among
        them, would add 0.9 %.
    mode
        O, X, or ISOTROPIC to ignore the magnetic field.
    b_enu_t
        Magnetic field (east, north, up) in tesla, as in `ProfileMedium`; needed for O and X.
    lat_deg, lon_deg
        Place. It matters only for a `FieldModel`.
    top_km
        Height at which the integrals end (None: the highest level). A wave that is reflected lower down has the absorption up to there.
    two_way
        Multiply by two: up and down again.
    params
        Settings (None: the shipped ones).
    """
    p = params or default_parameters()
    if missing := [n for n in ("n2_m3", "o2_m3") if n not in neutrals]:
        raise MissingInputError(f"neutrals has no {', '.join(missing)}")
    gases = {n: np.asarray(v, dtype=float) for n, v in neutrals.items()}
    ne = np.asarray(ne_m3, dtype=float)
    momentum = electron_neutral_hz(te_k, **gases, params=p) + electron_ion_hz(ne, te_k, params=p)
    mono = mono_energetic_from_density_hz(np.sum(np.broadcast_arrays(*gases.values()), axis=0), te_k, params=p)
    top = float(np.max(np.asarray(alt_km, dtype=float))) if top_km is None else top_km
    # a medium holds the momentum-transfer frequency 5/2 nu_m, from which the Sen-Wyller model takes nu_m itself
    cases: dict[str, tuple[FloatArray, Model]] = {
        "ah_schunk_nagy": (momentum, "appleton_hartree"),
        "ah_5_2": (2.5 * mono, "appleton_hartree"),
        "ah_3_2": (1.5 * mono, "appleton_hartree"),
        "sen_wyller": (2.5 * mono, "sen_wyller"),
    }
    loss, phase = {}, {}
    for name, (nu, model) in cases.items():
        medium = ProfileMedium(alt_km, ne, nu_hz=np.broadcast_to(nu, ne.shape), b_enu_t=b_enu_t, params=p)
        share = 1.0 if model == "sen_wyller" else None
        how: dict[str, Any] = {"lat_deg": lat_deg, "lon_deg": lon_deg, "mode": mode, "model": model, "neutral_share": share}
        how |= {"top_km": top, "two_way": two_way, "params": p}
        loss[name] = vertical_absorption(medium, freqs_hz, **how).total_db
        phase[name] = vertical_excess_phase(medium, freqs_hz, **how)
    freq = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    return MethodComparison(freq, loss, phase, Mode(mode), two_way, {"top_km": top, "parameters": p.fingerprint()})


__all__ = ["METHODS", "MethodComparison", "compare_methods"]
