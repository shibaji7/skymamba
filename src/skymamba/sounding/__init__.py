# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""What a sounder or a link sees: ionograms, maximum usable frequency, skip distance and coverage."""

from __future__ import annotations

from ._layers import Layer
from .landing import Limit, SkipDistance, coverage, skip_distance
from .oblique import oblique_ionogram
from .table import Table, read_table
from .usable import Muf, MufEstimate, muf, muf_estimate
from .vertical import blanketing_frequency_hz, vertical_ionogram

__all__ = [
    "Layer",
    "Limit",
    "Muf",
    "MufEstimate",
    "SkipDistance",
    "Table",
    "blanketing_frequency_hz",
    "coverage",
    "muf",
    "muf_estimate",
    "oblique_ionogram",
    "read_table",
    "skip_distance",
    "vertical_ionogram",
]
