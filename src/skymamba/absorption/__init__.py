# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption at vertical incidence and along a ray, on maps, with its sensitivity to the inputs and the method, and the excess phase."""

from __future__ import annotations

from .along_ray import absorption_along_ray
from .maps import AbsorptionMap, absorption_map, highest_affected_frequency
from .methods import METHODS, MethodComparison, compare_methods
from .phase import vertical_excess_phase
from .uncertainty import ScaledMedium, Spread, absorption_spread
from .vertical import VerticalAbsorption, vertical_absorption

__all__ = [
    "METHODS",
    "AbsorptionMap",
    "MethodComparison",
    "ScaledMedium",
    "Spread",
    "VerticalAbsorption",
    "absorption_along_ray",
    "absorption_map",
    "absorption_spread",
    "compare_methods",
    "highest_affected_frequency",
    "vertical_absorption",
    "vertical_excess_phase",
]
