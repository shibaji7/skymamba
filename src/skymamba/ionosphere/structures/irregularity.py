# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Field-aligned random irregularities with a power-law spectrum, everywhere or only in a bubble or its walls.

In-situ spectra of equatorial irregularities follow a power law with a one-dimensional index of 2 to 2.5 (Kil and Heelis 1998, JGR 103,
3969) or near 5/3 at the larger scales (Ivarsen et al. 2025, arXiv:2506.08665). Structures near 1 km occur at the edges of bubbles.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, Self

import numpy as np
import numpy.typing as npt

from ...contracts import FloatArray, StructureState, ThinLayer, thin_layers
from ...errors import InputError
from ._common import FromParameters, require_finite, require_positive, require_seed, require_within, shipped
from ._dipole import DipoleFrame
from ._random import GaussianField, PowerLawSpectrum, positive_factor
from ._shapes import ramp
from ._sphere import locate
from .bubble import PlasmaBubble

Region = Literal["inside", "walls"]
_REGIONS = ("inside", "walls")
_FADE = 0.2  # last part of max_apex_km
_WALLS_STEEPER = 2.0  # 4 w (1 - w) rises within half the length of w


class Envelope(Protocol):
    """Where the irregularities are: a weight between 0 and 1. `PlasmaBubble` is one."""

    def weight(
        self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Weight, its gradient per km (``S + (3,)``) and its rate of change per s."""
        ...


@dataclass(frozen=True)
class IrregularityField(FromParameters):
    """Random density factor that is constant along dipole field lines and isotropic in the magnetic equatorial plane.

    The factor is ``F = exp(s g - s^2/2)``, ``s^2 = ln(1 + rms^2)``, with ``g`` a Gaussian random field of unit variance. It has mean 1
    and standard deviation ``rms`` over the seeds. **The density is never negative**, for any ``rms``: an exponential is positive, and
    with an envelope ``e`` the factor is ``1 + e (F - 1)``, which lies between 1 and ``F``. The spectrum given is that of ``g``;
    for ``rms`` up to about 0.3 that of the density is the same.

    The two coordinates are the distance to the magnetic east and the apex height, true lengths on the magnetic equator at
    ``reference_km``; elsewhere they shrink as the field lines converge, so the field is for low magnetic latitudes. It fades out on
    lines with an apex between 80 % and 100 % of ``max_apex_km``: with the default 3000 km nothing is left beyond a magnetic latitude of 33
    degrees at 300 km height (``cos^2 = (Re + height) / (Re + max_apex_km)``). The pattern does not repeat, so every bubble of a row has
    its own. Scales below ``spectrum.inner_km`` are not there: a field for scintillation of
    waves whose Fresnel scale is smaller needs a smaller one.

    **Steps of a ray tracer.** With an envelope, `thin_layers` declares the edges of the envelope, so that no ray steps over it. The
    irregularities themselves are not declared: a ray inside them meets them in every step, and the error control of the solver then
    follows them. For 15 MHz rays through a bubble with the default field, steps of up to 5 km with a relative tolerance of 1e-11 end within
    2 m of steps of 0.1 km, with a tenth of the work; a tolerance of 1e-9 leaves 140 m. Without an envelope the field is at all heights
    and nothing is declared.
    """

    seed: int
    """The same seed gives the same field."""
    lon_deg: float
    """Longitude at which the field is anchored on the magnetic equator."""
    equator_lat_deg: float = 0.0
    """Geographic latitude of the magnetic equator at that longitude."""
    declination_deg: float = 0.0
    """Magnetic declination there, positive to the east."""
    rms: float = shipped("irregularity.rms")
    """Standard deviation of the factor where the envelope is 1."""
    spectrum: PowerLawSpectrum = field(default_factory=PowerLawSpectrum, metadata={"part": PowerLawSpectrum})
    """Scales and index."""
    reference_km: float = shipped("irregularity.reference_km")
    """Height on the magnetic equator at which the scales are true."""
    drift_m_s: float = 0.0
    """Zonal drift, positive to the magnetic east, on the equator at ``reference_km``."""
    max_apex_km: float = shipped("irregularity.max_apex_km")
    """Field lines with a higher apex carry no irregularities."""
    envelope: Envelope | None = None
    """Where the irregularities are. None: everywhere."""
    region: Region = "inside"
    """``"inside"``: the weight ``w`` of the envelope. ``"walls"``: ``4 w (1 - w)``, largest where ``w`` is one half."""

    def __post_init__(self) -> None:
        require_finite(self, "lon_deg", "declination_deg", "drift_m_s")
        require_positive(self, "rms", "reference_km")
        require_within(self, "equator_lat_deg", -90.0, 90.0)
        require_positive(self, "max_apex_km")
        require_seed(self)
        if not isinstance(self.spectrum, PowerLawSpectrum):
            raise InputError(f"IrregularityField.spectrum must be a PowerLawSpectrum, got {self.spectrum!r}")
        if self.envelope is not None and not callable(getattr(self.envelope, "weight", None)):
            raise InputError(f"IrregularityField.envelope must have a method weight, as PlasmaBubble has, got {self.envelope!r}")
        if self.region not in _REGIONS:
            raise InputError(f"IrregularityField.region must be one of {', '.join(_REGIONS)}, got {self.region!r}")

    @classmethod
    def in_bubble(cls, bubble: PlasmaBubble, seed: int, region: Region = "walls", **values: Any) -> Self:
        """Irregularities in a bubble or its walls that share its field lines and drift with it.

        Parameters
        ----------
        bubble
            The bubble, or the row of bubbles.
        seed
            Seed of the field.
        region
            ``"walls"`` or ``"inside"``.
        **values
            Other arguments of the class, such as ``rms`` and ``spectrum``.
        """
        return cls(
            seed=seed,
            lon_deg=bubble.lon_deg,
            equator_lat_deg=bubble.equator_lat_deg,
            declination_deg=bubble.declination_deg,
            reference_km=bubble.reference_km,
            drift_m_s=bubble.drift_m_s,
            envelope=bubble,
            region=region,
            **values,
        )

    def reseeded(self, seed: int) -> Self:
        """The same field with another seed: one more member of an ensemble."""
        return replace(self, seed=seed)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Those of the envelope, with steeper edges if only its walls are filled; none without an envelope."""
        steeper = _WALLS_STEEPER if self.region == "walls" else 1.0
        return tuple(
            replace(part, scale_km=part.scale_km / steeper, horizontal_scale_km=part.horizontal_scale_km / steeper)
            for part in thin_layers(self.envelope)
        )

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> StructureState:
        """Factor with its gradient and rate of change; nothing is added."""
        pos = locate(lat_deg, lon_deg, alt_km)
        dipole = DipoleFrame.at(self.equator_lat_deg, self.lon_deg, self.declination_deg, self.reference_km)
        motion = dipole.motion(self.drift_m_s)
        x, apex = dipole.coordinates(pos, motion, time_s)
        pattern = GaussianField(self.spectrum, self.seed)
        factor, to_x, to_apex = positive_factor(pattern, self.rms, x.value, apex.value - self.reference_km)
        factor, to_x, to_apex = self._faded(factor, to_x, to_apex, apex.value)
        grad = np.empty((*pos.alt_km.shape, 3))
        grad[..., 0] = to_x * x.east + to_apex * apex.east
        grad[..., 1] = to_x * x.north + to_apex * apex.north
        grad[..., 2] = to_apex * apex.up
        rate = motion.rate(pos, grad)
        if self.envelope is not None:
            e, grad_e, rate_e = self._weight(self.envelope, lat_deg, lon_deg, alt_km, time_s)
            grad = e[..., None] * grad + (factor - 1.0)[..., None] * grad_e
            rate = e * rate + (factor - 1.0) * rate_e
            factor = 1.0 + e * (factor - 1.0)
        nothing = np.zeros(pos.alt_km.shape)
        return StructureState(factor, grad, rate, nothing, np.zeros(grad.shape), nothing.copy())

    def _faded(
        self, factor: FloatArray, to_x: FloatArray, to_apex: FloatArray, apex_km: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The factor and its slopes, brought back to 1 on the highest field lines."""
        keep, slope = ramp(self.max_apex_km - apex_km, _FADE * self.max_apex_km)
        return 1.0 + keep * (factor - 1.0), keep * to_x, keep * to_apex - slope * (factor - 1.0)

    def _weight(
        self, envelope: Envelope, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        w, grad, rate = envelope.weight(lat_deg, lon_deg, alt_km, time_s)
        if self.region == "inside":
            return w, grad, rate
        slope = 4.0 * (1.0 - 2.0 * w)
        return 4.0 * w * (1.0 - w), slope[..., None] * grad, slope * rate


__all__ = ["Envelope", "IrregularityField", "PowerLawSpectrum", "Region"]
