# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Figures in three dimensions: rays and power over the round Earth.

The figures need matplotlib; `interactive_globe`, for a browser, also needs plotly (extra ``plots3d``).

It is apart from `skymamba.plots`, the flat figures, and is loaded only when you import it. The land and coastlines come with skymamba:
nothing is downloaded. As in `skymamba.plots`, every function returns the axes it drew on, and shows or saves nothing.
"""

from __future__ import annotations

from .globe import GlobeView, plot_globe, plot_line, plot_map, plot_rays, plot_surface, surface_height_km
from .interactive import interactive_globe
from .power import plot_beam_on_ground, plot_power_on_ground, plot_power_on_wall

__all__ = [
    "GlobeView",
    "interactive_globe",
    "plot_beam_on_ground",
    "plot_globe",
    "plot_line",
    "plot_map",
    "plot_power_on_ground",
    "plot_power_on_wall",
    "plot_rays",
    "plot_surface",
    "surface_height_km",
]
