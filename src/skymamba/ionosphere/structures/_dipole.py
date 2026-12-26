# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Coordinates across the lines of a dipole field: magnetic longitude and apex height.

The dipole is at the centre of the Earth. Its axis is set by one point on the magnetic equator and the declination there, so it can be
matched to the real field at the longitude of interest. A field line is ``r = r_apex cos^2(magnetic latitude)`` in a plane of constant
magnetic longitude: both coordinates are constant along it, and so is anything that depends on them alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Self

import numpy as np

from ...constants import RE_KM
from ...contracts import FloatArray
from ._sphere import Frame, Horizontal, Motion, Position

_COS2_MIN = 1.0e-6


class Apex(NamedTuple):
    """Height at which the field line through each point crosses the magnetic equator, and its derivatives per km."""

    value: FloatArray
    east: FloatArray
    north: FloatArray
    up: FloatArray


class Shrink(NamedTuple):
    """Real lengths, for a length of 1 in the coordinates across the field, where they are shortest between two heights."""

    zonal: float
    """Level, for a length to the magnetic east."""
    apex_level: float
    """Level (north to south), for a length in apex height."""
    apex_height: float
    """Vertical, for a length in apex height."""

    @classmethod
    def between(cls, bottom_km: float, top_km: float, reference_km: float) -> Self:
        """Shortest lengths on the lines with an apex up to ``top_km``, from there down to ``bottom_km``."""
        cos2 = (RE_KM + bottom_km) / (RE_KM + top_km)
        tangent = max(float(np.sqrt(1.0 / cos2 - 1.0)), _COS2_MIN)
        return cls((RE_KM + bottom_km) / (RE_KM + reference_km) * float(np.sqrt(cos2)), cos2 / (2.0 * tangent), cos2)


@dataclass(frozen=True)
class DipoleFrame:
    """The two coordinates that are constant along a field line."""

    frame: Frame

    @classmethod
    def at(cls, equator_lat_deg: float, lon_deg: float, declination_deg: float, reference_km: float) -> Self:
        """Dipole whose equator passes through a point, with this declination there."""
        return cls(Frame.at(equator_lat_deg, lon_deg, declination_deg + 90.0, RE_KM + reference_km))

    def motion(self, eastward_m_s: float) -> Motion:
        """Magnetic eastward motion, at this speed on the equator at the reference height."""
        return Motion.along(self.frame, eastward_m_s)

    def coordinates(self, pos: Position, motion: Motion, time_s: float) -> tuple[Horizontal, Apex]:
        """Distance to the magnetic east in km (on the equator at the reference height), and apex height."""
        frame = motion.moved(self.frame, time_s)
        up, east, north = pos.components(frame.left)  # the dipole axis: up is the sine of the magnetic latitude
        inverse = 1.0 / np.maximum(1.0 - up * up, _COS2_MIN)
        slope = 2.0 * up * inverse * inverse
        return frame.along(pos), Apex(pos.r_km * inverse - RE_KM, slope * east, slope * north, inverse)
