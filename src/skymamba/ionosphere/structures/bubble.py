# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Equatorial plasma bubbles: depletions that follow the magnetic field.

A bubble multiplies the background by ``1 - depth * w``, where ``w`` depends only on the field line: the tube is depleted from its apex
above the magnetic equator down to its feet north and south of it. The depletion fades out at ``foot_km``, because the E region is kept
up by local production and is not emptied by a bubble above it. A fully developed bubble is about 100 km wide (Huang et al. 2012, JGR
117, A02314); bubbles drift east at 100 to 200 m/s on quiet nights (Zakharenkova et al. 2023, doi 10.1029/2023SW003438) and tilt to the
west with height (Liu et al. 2011, Ann. Geophys. 29, 749).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from ...constants import RE_KM
from ...contracts import FloatArray, StructureState, ThinLayer
from ...errors import InputError
from ._common import FromParameters, require_finite, require_positive, require_within, shipped
from ._dipole import DipoleFrame, Shrink
from ._shapes import RAMP_STEEPNESS, ramp, window
from ._sphere import locate

_MAX_TILT_DEG = 80.0


@dataclass(frozen=True)
class PlasmaBubble(FromParameters):
    """A bubble, or a row of equal bubbles, aligned with a dipole field.

    Distances to the east are measured on the magnetic equator at ``reference_km``, halfway between bottom and top. Away from it a
    flux tube narrows as ``r cos(magnetic latitude)``. Value, gradient and curvature are continuous everywhere.

    `thin_layers` declares the bubble to the solvers; for a solver that does not read it, keep ``max_step_km`` below half of ``wall_km``.

    In a `skymamba.ionosphere.analytic.PerturbedMedium` a sporadic-E layer below the feet is the same before and after the bubble. With
    ``foot_km=None`` put the bubble before the layer, or it depletes the layer too.
    """

    lon_deg: float
    """Longitude of the centre of the bubble (or of the row) on the magnetic equator."""
    equator_lat_deg: float = 0.0
    """Geographic latitude of the magnetic equator at that longitude."""
    declination_deg: float = 0.0
    """Magnetic declination there, positive to the east."""
    depth: float = shipped("bubble.depth")
    """Fraction of the density that is removed inside, 0 to 1."""
    width_km: float = shipped("bubble.width_km")
    """Zonal width between the places where half of ``depth`` is reached."""
    wall_km: float = shipped("bubble.wall_km")
    """Length of the ramp from outside to inside. See `wall_gradient_km`."""
    bottom_km: float = shipped("bubble.bottom_km")
    """Apex height at which half of ``depth`` is reached at the bottom."""
    top_km: float = shipped("bubble.top_km")
    """The same at the top."""
    cap_km: float = shipped("bubble.cap_km")
    """Length of the ramps at the bottom and at the top."""
    foot_km: float | None = shipped("bubble.foot_km")
    """Real height (not apex height) at which half of the depletion is left at the feet of the field lines. None: it reaches the ground."""
    foot_ramp_km: float = shipped("bubble.foot_ramp_km")
    """Length of the ramp there. Below ``foot_km - foot_ramp_km / 2`` the density is untouched."""
    tilt_west_deg: float = 0.0
    """Angle from the vertical in the equatorial plane at ``reference_km``; positive leans to the west with height."""
    drift_m_s: float = 0.0
    """Zonal drift, positive to the magnetic east, on the equator at ``reference_km``. The bubble moves without changing."""
    count: int = 1
    """Number of equal bubbles."""
    spacing_km: float | None = None
    """Distance between their centres."""

    def __post_init__(self) -> None:
        require_finite(self, "lon_deg", "declination_deg", "drift_m_s")
        require_positive(self, "width_km", "wall_km", "bottom_km", "top_km", "cap_km", "foot_ramp_km")
        require_within(self, "equator_lat_deg", -90.0, 90.0)
        require_within(self, "depth", 0.0, 1.0)
        require_within(self, "tilt_west_deg", -_MAX_TILT_DEG, _MAX_TILT_DEG)
        if self.wall_km > self.width_km:
            raise InputError(f"wall_km ({self.wall_km:g}) must not exceed width_km ({self.width_km:g}), or depth is not reached")
        if self.top_km - self.bottom_km < self.cap_km:
            raise InputError(f"top_km must be at least cap_km ({self.cap_km:g}) above bottom_km ({self.bottom_km:g})")
        if self.foot_km is not None:
            require_within(self, "foot_km", 0.0, self.bottom_km)
        if not isinstance(self.count, int | np.integer) or self.count < 1:
            raise InputError(f"PlasmaBubble.count must be a whole number of at least 1, got {self.count!r}")
        if self.count > 1:
            require_positive(self, "spacing_km")
            if (self.spacing_km or 0.0) < self.width_km + self.wall_km:
                raise InputError(
                    f"spacing_km must be at least width_km + wall_km = {self.width_km + self.wall_km:g}: bubbles overlap"
                )
        self._require_room()

    def _require_room(self) -> None:
        """Raise unless the row and its lean end before the far side of the Earth, where the distance to the east jumps."""
        lean = 0.5 * (self.top_km - self.bottom_km + self.cap_km) * abs(np.tan(np.radians(self.tilt_west_deg)))
        length = (self.count - 1) * (self.spacing_km or 0.0) + self.width_km + self.wall_km + 2.0 * lean
        circumference = 2.0 * np.pi * (RE_KM + self.reference_km)
        if length > circumference:
            raise InputError(f"{length:.0f} km of bubbles, with their tilt, do not fit around the Earth ({circumference:.0f} km)")

    @property
    def reference_km(self) -> float:
        """Height on the magnetic equator at which zonal distances are measured."""
        return 0.5 * (self.bottom_km + self.top_km)

    @property
    def wall_gradient_km(self) -> float:
        """Shortest gradient scale of the wall: ``depth`` divided by the steepest slope of the factor, km."""
        return self.wall_km / RAMP_STEEPNESS

    def weight(
        self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``w`` (1 inside, 0 outside), its gradient per km (``S + (3,)``) and its rate of change per s."""
        pos = locate(lat_deg, lon_deg, alt_km)
        dipole = DipoleFrame.at(self.equator_lat_deg, self.lon_deg, self.declination_deg, self.reference_km)
        motion = dipole.motion(self.drift_m_s)
        x, apex = dipole.coordinates(pos, motion, time_s)
        lean = np.tan(np.radians(self.tilt_west_deg))
        height = apex.value - self.reference_km
        zonal, across_wall = window(self._from_nearest(x.value + lean * height), self.width_km, self.wall_km)
        vertical, along_height = window(height, self.top_km - self.bottom_km, self.cap_km)
        foot, foot_slope = self._foot(pos.alt_km)
        to_x = across_wall * vertical * foot
        to_apex = zonal * along_height * foot + lean * to_x
        grad = np.empty((*pos.alt_km.shape, 3))
        grad[..., 0] = to_x * x.east + to_apex * apex.east
        grad[..., 1] = to_x * x.north + to_apex * apex.north
        grad[..., 2] = to_apex * apex.up + zonal * vertical * foot_slope
        return zonal * vertical * foot, grad, motion.rate(pos, grad)

    def _foot(self, alt_km: FloatArray) -> tuple[FloatArray, FloatArray]:
        """What is left of the depletion at a height, and its slope."""
        if self.foot_km is None:
            return np.ones(alt_km.shape), np.zeros(alt_km.shape)
        return ramp(alt_km - self.foot_km + 0.5 * self.foot_ramp_km, self.foot_ramp_km)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Heights of the bubble, at any place and time, with the shortest gradient scales of its walls, its edges and its feet.

        Each scale is that of a full depletion divided by the steepest slope. Off the equator the flux tubes narrow, which is included.
        """
        low = 0.0 if self.foot_km is None else max(self.foot_km - 0.5 * self.foot_ramp_km, 0.0)
        high = self.top_km + 0.5 * self.cap_km
        shrink = Shrink.between(low, high, self.reference_km)
        lean = abs(np.tan(np.radians(self.tilt_west_deg)))
        in_apex = min(self.cap_km, self.wall_km / lean if lean > 0.0 else np.inf)
        in_height = min(in_apex * shrink.apex_height, np.inf if self.foot_km is None else self.foot_ramp_km)
        level = min(self.wall_km * shrink.zonal, in_apex * shrink.apex_level)
        return (ThinLayer(low, high, float(in_height / RAMP_STEEPNESS), float(level / RAMP_STEEPNESS)),)

    def _from_nearest(self, x: FloatArray) -> FloatArray:
        """Distance to the centre of the nearest bubble of the row."""
        if self.count == 1 or self.spacing_km is None:
            return x
        half = 0.5 * (self.count - 1)
        nearest = np.clip(np.round(x / self.spacing_km + half), 0.0, 2.0 * half) - half
        return np.asarray(x - nearest * self.spacing_km)

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> StructureState:
        """Factor ``1 - depth * w`` with its gradient and rate of change; nothing is added."""
        w, grad, rate = self.weight(lat_deg, lon_deg, alt_km, time_s)
        return StructureState(
            factor=1.0 - self.depth * w,
            grad_factor_km=-self.depth * grad,
            dfactor_dt_s=-self.depth * rate,
            added_ne_m3=np.zeros(w.shape),
            grad_added_m3_km=np.zeros(grad.shape),
            dadded_dt_m3_s=np.zeros(w.shape),
        )


def bubble_train(bubble: PlasmaBubble, count: int, spacing_km: float) -> PlasmaBubble:
    """Row of ``count`` copies of a bubble along the magnetic equator, centred on it, as one structure.

    It costs as much as a single bubble. Bubbles that differ from each other are given to
    `skymamba.ionosphere.analytic.PerturbedMedium` one by one; where they overlap their factors multiply.

    Parameters
    ----------
    bubble
        The bubble to repeat.
    count
        Number of bubbles.
    spacing_km
        Distance between centres, on the magnetic equator at the reference height; at least the width plus one wall.
    """
    return replace(bubble, count=count, spacing_km=spacing_km)


__all__ = ["PlasmaBubble", "bubble_train"]
