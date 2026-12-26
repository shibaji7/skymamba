# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Figures of media, rays, ionograms, maps and fields. They need the extra ``plots`` (matplotlib).

Every function takes an optional ``ax``, returns the axes it drew on, and shows or saves nothing. Without ``ax`` it makes a new pyplot
figure. The settings of matplotlib are never changed; `style` gives settings for print, for use in a ``with`` block.
"""

from __future__ import annotations

from ._style import style
from .field import plot_along_ground, plot_field
from .ground import plot_absorption_map, plot_landings, plot_map
from .ionogram import plot_ionogram
from .profile import plot_collision_profile, plot_density_profile, plot_index_profile, plot_profiles
from .section import SectionPlane, plot_rays, plot_section

__all__ = [
    "SectionPlane",
    "plot_absorption_map",
    "plot_along_ground",
    "plot_collision_profile",
    "plot_density_profile",
    "plot_field",
    "plot_index_profile",
    "plot_ionogram",
    "plot_landings",
    "plot_map",
    "plot_profiles",
    "plot_rays",
    "plot_section",
    "style",
]
