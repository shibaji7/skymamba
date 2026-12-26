# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Sporadic-E layers: thin, dense, and patchy, tilted or rippled.

The layer is density **added** to the background, because at night the E region is almost empty and a factor would have nothing to
multiply. Rockets found layers 0.5 to 2 km thick (Seddon, NASA TN D-1043).
Bands some 30 km apart are explained by Kelvin-Helmholtz billows in the neutral wind (Hysell and Larsen 2021, doi 10.1029/2021JA029257).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, Self

import numpy as np
import numpy.typing as npt

from ...constants import RE_KM
from ...contracts import FloatArray, StructureState, ThinLayer
from ...errors import InputError
from ...parameters import ParameterSet, default_parameters
from ...units import density_from_plasma_frequency_m3
from ._common import FromParameters, require_finite, require_positive, require_seed, require_within, shipped
from ._random import GaussianField, PowerLawSpectrum, largest_factor, positive_factor
from ._shapes import RAMP_STEEPNESS, SECH2_FWHM, sech2, window
from ._sphere import M_PER_KM, Frame, Horizontal, Motion, Position, locate

_MAX_TILT_DEG = 60.0
_ROUNDING = 1.0e-12
_LEFT_OUTSIDE = 0.01  # largest density outside the declared heights, as a fraction of added_peak_ne_m3
_FOES = "sporadic_e.foEs_hz"


class Modulation(Protocol):
    """A horizontal pattern that multiplies the density of a layer. It must not be negative, and 1 means no change.

    It may have two attributes that `SporadicELayer.thin_layers` passes on to the solvers: ``shortest_km``, the shortest length over
    which it changes, and ``largest``, its largest value. Without them no horizontal scale is declared for it and it is taken not to
    exceed 1: a solver may then step over small patches, and the declared heights may be too narrow.
    """

    def __call__(self, ahead_km: FloatArray, left_km: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Value and its derivatives per km, at distances from the centre of the layer along its azimuth and to the left of it."""
        ...


@dataclass(frozen=True)
class SlopingLayer(ThinLayer):
    """The heights of a tilted layer: those of all places, as for every `ThinLayer`, and with `above` those over single places.

    A solver that knows where its ray is can then take short steps only where the layer is.
    """

    above: Callable[[FloatArray, FloatArray, float], tuple[FloatArray, FloatArray, FloatArray]] = field(
        kw_only=True, repr=False, compare=False
    )
    """Called with latitudes, longitudes (degrees) and the time (s): lowest and highest height there, km, and how steeply both rise
    along the ground, km per km."""


@dataclass(frozen=True)
class WaveModulation:
    """Sum of sinusoids, ``1 + sum a_i cos(2 pi s_i / wavelength_i + phase_i)``: regular patches.

    ``s_i`` is the distance from the centre of the layer towards ``directions_deg[i]``, on the plane of its distances along and across
    its azimuth. Those are true near the great circle along the azimuth and shrink away from it: 30 km waves are 29.6, 28.6 and 24.5 km
    long at 1000, 2000 and 4000 km to the side. The amplitudes may not add up to more than 1, so the density is never negative.
    The phase is that of a cosine: 0 puts a maximum at the centre (the billows of `SporadicELayer` are a sine).
    """

    amplitudes: Sequence[float]
    wavelengths_km: Sequence[float]
    directions_deg: Sequence[float]
    """Clockwise from the azimuth of the layer (``SporadicELayer.azimuth_deg``), not from north."""
    phases_deg: Sequence[float] | None = None

    def __post_init__(self) -> None:
        phases = [0.0] * len(self.amplitudes) if self.phases_deg is None else self.phases_deg
        columns = (self.amplitudes, self.wavelengths_km, self.directions_deg, phases)
        if len({len(c) for c in columns}) != 1:
            raise InputError(f"WaveModulation needs one value per wave, got {[len(c) for c in columns]}")
        if not np.isfinite(np.asarray(columns, dtype=float)).all() or min(self.wavelengths_km, default=1.0) <= 0.0:
            raise InputError("WaveModulation needs finite numbers and positive wavelengths")
        if sum(abs(a) for a in self.amplitudes) > 1.0 + _ROUNDING:
            raise InputError(f"the amplitudes {list(self.amplitudes)} add up to more than 1: the density would be negative")

    @property
    def largest(self) -> float:
        """Largest value that the pattern can have."""
        return 1.0 + sum(abs(a) for a in self.amplitudes)

    @property
    def shortest_km(self) -> float:
        """Shortest wavelength over 2 pi."""
        return min((w / (2.0 * np.pi) for a, w in zip(self.amplitudes, self.wavelengths_km, strict=True) if a), default=np.inf)

    def __call__(self, ahead_km: FloatArray, left_km: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Value and derivatives."""
        phases = [0.0] * len(self.amplitudes) if self.phases_deg is None else self.phases_deg
        value, along, across = np.ones(ahead_km.shape), np.zeros(ahead_km.shape), np.zeros(ahead_km.shape)
        for a, wavelength, direction, phase in zip(
            self.amplitudes, self.wavelengths_km, self.directions_deg, phases, strict=True
        ):
            k, angle = 2.0 * np.pi / wavelength, np.radians(direction)
            kx, ky = k * np.cos(angle), -k * np.sin(angle)
            argument = kx * ahead_km + ky * left_km + np.radians(phase)
            slope = -a * np.sin(argument)
            value += a * np.cos(argument)
            along += kx * slope
            across += ky * slope
        return np.maximum(value, 0.0), along, across


@dataclass(frozen=True)
class RandomModulation:
    """Seeded random patches of mean 1 and relative standard deviation ``rms`` over the seeds, always positive.

    The logarithm of the pattern is a Gaussian random field with the given spectrum, isotropic in the horizontal plane. For a small
    ``rms`` the pattern has the same spectrum; for a large one it is dense clouds in a thin layer (a layer that blankets in places). It
    does not repeat. Like the waves of `WaveModulation` it is compressed far from the great circle along the azimuth, by 1.2, 4.7 and
    18 % at 1000, 2000 and 4000 km.
    """

    seed: int
    rms: float
    spectrum: PowerLawSpectrum

    def __post_init__(self) -> None:
        require_positive(self, "rms")
        require_seed(self)
        if not isinstance(self.spectrum, PowerLawSpectrum):
            raise InputError(f"RandomModulation.spectrum must be a PowerLawSpectrum, got {self.spectrum!r}")

    @property
    def largest(self) -> float:
        """Value exceeded at fewer than one place in 10^9."""
        return largest_factor(self.rms)

    @property
    def shortest_km(self) -> float:
        """Half the inner scale."""
        return self.spectrum.shortest_km

    def __call__(self, ahead_km: FloatArray, left_km: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Value and derivatives."""
        return positive_factor(GaussianField(self.spectrum, self.seed), self.rms, ahead_km, left_km)


@dataclass(frozen=True)
class SporadicELayer(FromParameters):
    """A sporadic-E layer: ``added = peak * patch * modulation * sech^2((h - height) / scale)``.

    Lengths along the ground are measured at the height of the layer. The layer has the shape of the symmetric Epstein layer, whose
    reflection is known exactly (`skymamba.ionosphere.analytic.EpsteinLayer`).

    **Peak and foEs.** Densities add, so over a background ``n_b`` the plasma frequency at the peak is ``sqrt(foEs^2 + f_b^2)``. If
    ``foEs_hz`` is a measured value that already contains the background, give ``background_ne_m3``, the background density at the
    height of the layer: it is subtracted. foEs is taken as the plasma frequency of the peak; an ionosonde can see partial
    reflections from a sharp layer above it. With a modulation, foEs belongs to the places where the modulation is 1.

    In a `skymamba.ionosphere.analytic.PerturbedMedium` structures act in order: one that reaches the height of the layer, such as an
    `IrregularityField` without an envelope or a `PlasmaBubble` with ``foot_km=None``, changes the layer if it comes after it.
    """

    lat_deg: float
    lon_deg: float
    """Centre of the patch, and the point about which tilt and billows are measured."""
    foEs_hz: float | None = None
    """Plasma frequency of the peak. Default from the parameters, unless ``peak_ne_m3`` is given."""
    peak_ne_m3: float | None = None
    """Density added at the peak, m^-3, instead of ``foEs_hz``."""
    background_ne_m3: float = 0.0
    """Background density already contained in ``foEs_hz``."""
    height_km: float = shipped("sporadic_e.height_km")
    """Height of the peak above the centre."""
    thickness_km: float = shipped("sporadic_e.thickness_km")
    """Full vertical width at half the peak density."""
    thickness_below: float = 0.5
    """Share of the thickness that lies below the peak. If it is not 0.5 the curvature jumps at the peak; value and slope do not."""
    length_km: float | None = None
    """Length of the patch along ``azimuth_deg``, between half densities. None: unlimited."""
    width_km: float | None = None
    """Width of the patch across ``azimuth_deg``. None: unlimited."""
    azimuth_deg: float = 0.0
    """Orientation of the patch and of its modulation, clockwise from north."""
    edge_km: float = shipped("sporadic_e.edge_km")
    """Length of the smooth edge, from full density to none."""
    tilt_deg: float = 0.0
    """The layer rises by this angle from the local horizontal. Use it with a patch: a tilted layer without limits rises without limits."""
    tilt_azimuth_deg: float = 0.0
    """Direction in which it rises."""
    billow_amplitude_km: float = 0.0
    """Amplitude of a sinusoidal height modulation: the layer follows the billows without breaking."""
    billow_wavelength_km: float = shipped("sporadic_e.billow_wavelength_km")
    billow_azimuth_deg: float = 0.0
    """Direction in which the height oscillates."""
    billow_phase_deg: float = 0.0
    """Phase of a sine: with 0 the centre is at ``height_km`` and the layer rises from there towards ``billow_azimuth_deg``."""
    modulation: Modulation | None = None
    """Horizontal pattern of the density, for example `WaveModulation` or `RandomModulation`."""
    drift_m_s: float = 0.0
    """Speed of the whole pattern along the great circle through the centre."""
    drift_azimuth_deg: float = 90.0
    rise_m_s: float = 0.0
    """Vertical speed, positive upwards."""
    rise_time_s: float = shipped("sporadic_e.rise_time_s")
    """Longest time before or after the reference time at which a rising or sinking layer may be asked for. `thin_layers` covers the
    heights that it reaches until then; a later time is an error, because a ray tracer could step over the layer without a sign."""
    _peak: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        numbers = ("lon_deg", "azimuth_deg", "tilt_azimuth_deg", "billow_amplitude_km", "billow_azimuth_deg", "billow_phase_deg")
        require_finite(self, *numbers, "drift_m_s", "drift_azimuth_deg", "rise_m_s", "background_ne_m3")
        require_positive(self, "height_km", "thickness_km", "edge_km", "billow_wavelength_km", "rise_time_s")
        require_within(self, "lat_deg", -90.0, 90.0)
        require_within(self, "tilt_deg", -_MAX_TILT_DEG, _MAX_TILT_DEG)
        require_within(self, "thickness_below", 0.01, 0.99)
        for name in ("length_km", "width_km"):
            if getattr(self, name) is not None:
                require_positive(self, name)
                if getattr(self, name) < self.edge_km:
                    raise InputError(
                        f"SporadicELayer.{name} must be at least edge_km = {self.edge_km:g}, or the peak is not reached"
                    )
        if self.modulation is not None and not callable(self.modulation):
            raise InputError(f"SporadicELayer.modulation must be a function such as WaveModulation, got {self.modulation!r}")
        object.__setattr__(self, "_peak", self._peak_density())

    def _peak_density(self) -> float:
        if self.peak_ne_m3 is not None:
            if self.foEs_hz is not None or self.background_ne_m3 != 0.0:
                raise InputError("give peak_ne_m3 alone, or foEs_hz and optionally background_ne_m3")
            require_positive(self, "peak_ne_m3")
            return float(self.peak_ne_m3)
        if self.foEs_hz is None:
            object.__setattr__(self, "foEs_hz", default_parameters().number(_FOES))
        require_positive(self, "foEs_hz")
        total = float(density_from_plasma_frequency_m3(self.foEs_hz or 0.0))
        if not 0.0 <= self.background_ne_m3 < total:
            raise InputError(f"background_ne_m3 must be between 0 and the density of foEs, {total:.3g} m^-3")
        return total - self.background_ne_m3

    @classmethod
    def from_parameters(cls, params: ParameterSet, **values: Any) -> Self:
        """Build it with the defaults taken from ``params``; ``values`` are arguments of the class and win over them."""
        if values.get("peak_ne_m3") is None and values.get("foEs_hz") is None:
            values["foEs_hz"] = params.number(_FOES)
        return super().from_parameters(params, **values)

    @property
    def added_peak_ne_m3(self) -> float:
        """Density added at the peak of the layer, m^-3."""
        return self._peak

    @property
    def column_m2(self) -> float:
        """Electrons added per square metre of ground, where the patch and the modulation are 1."""
        return self._peak * 1.0e3 * 2.0 * self.thickness_km / SECH2_FWHM

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> StructureState:
        """Added density with its gradient and rate of change; the factor is 1."""
        if self.rise_m_s != 0.0 and abs(time_s) > self.rise_time_s:
            raise InputError(
                f"time_s = {time_s:g} is beyond rise_time_s = {self.rise_time_s:g} of a layer that rises or sinks: raise it"
            )
        pos = locate(lat_deg, lon_deg, alt_km)
        motion = Motion.along(self._frame(self.drift_azimuth_deg), self.drift_m_s, self.rise_m_s)
        height = self._height(pos, motion, time_s)
        cover = self._cover(pos, motion, time_s)
        below, above = self._scales()
        shape, slope = sech2(pos.alt_km - height.value, below, above)
        shape, slope = self._peak * shape, self._peak * slope
        grad = np.empty((*pos.alt_km.shape, 3))
        grad[..., 0] = shape * cover.east - cover.value * slope * height.east
        grad[..., 1] = shape * cover.north - cover.value * slope * height.north
        grad[..., 2] = cover.value * slope
        nothing = np.zeros(pos.alt_km.shape)
        return StructureState(
            factor=np.ones(pos.alt_km.shape),
            grad_factor_km=np.zeros_like(grad),
            dfactor_dt_s=nothing,
            added_ne_m3=np.asarray(cover.value * shape),
            grad_added_m3_km=grad,
            dadded_dt_m3_s=motion.rate(pos, grad),
        )

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Every height at which the layer adds more than 1 % of ``added_peak_ne_m3``, at any place and time.

        The range is about three scales on both sides of the peak, more if a modulation raises the density above ``added_peak_ne_m3``,
        widened by the billows, by the rise within ``rise_time_s``, and by the tilt over the patch. Drift along the ground changes
        nothing. **A tilted layer without both ``length_km`` and ``width_km`` rises all the way round the Earth, and so does the range:**
        other solvers then take short steps nearly everywhere, so give it a patch.

        ``scale_km`` is the shorter of the two vertical scales. ``horizontal_scale_km`` is the shortest of: that scale divided by the
        steepest slope of the tilt and the billows together, the gradient scale of the edge of the patch, and the ``shortest_km`` of the
        modulation. It is infinite for a level layer without limits.

        A tilted layer gives a `SlopingLayer`, which also knows the range above each place. The plane ray tracer and the soundings use
        it, so for them a layer without a patch costs no more than a level one.
        """
        below, above = self._scales()
        reach = self._reach_scales()
        spread = abs(self.billow_amplitude_km) + abs(self.rise_m_s) / M_PER_KM * self.rise_time_s
        slope = 2.0 * np.pi * abs(self.billow_amplitude_km) / self.billow_wavelength_km
        if self.tilt_deg != 0.0:
            tilt = float(abs(np.tan(np.radians(self.tilt_deg))))
            spread += tilt * self._reach_km()
            slope += tilt
        level = [float(getattr(self.modulation, "shortest_km", np.inf))]
        if slope > 0.0:
            level.append(min(below, above) / slope)
        if self.length_km is not None or self.width_km is not None:
            level.append(self.edge_km / RAMP_STEEPNESS)
        low, high = self.height_km - spread - reach * below, self.height_km + spread + reach * above
        declared = max(low, 0.0), high, min(below, above), min(level)
        return (ThinLayer(*declared) if self.tilt_deg == 0.0 else SlopingLayer(*declared, above=self._above),)

    def _reach_scales(self) -> float:
        """Distance from the peak, in vertical scales, beyond which the density is below ``_LEFT_OUTSIDE`` of the peak."""
        largest = max(float(getattr(self.modulation, "largest", 1.0)), 1.0)
        return float(np.arccosh(np.sqrt(largest / _LEFT_OUTSIDE)))

    def _above(self, lat_deg: FloatArray, lon_deg: FloatArray, time_s: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Lowest and highest height of the layer over places, and the slope of its tilt there, km per km."""
        motion = Motion.along(self._frame(self.drift_azimuth_deg), self.drift_m_s, self.rise_m_s)
        s = motion.moved(self._frame(self.tilt_azimuth_deg), time_s).along(locate(lat_deg, lon_deg, self.height_km))
        tilt = float(np.tan(np.radians(self.tilt_deg)))
        peak = self.height_km + motion.rise_km_s * time_s + tilt * s.value
        below, above = (abs(self.billow_amplitude_km) + self._reach_scales() * scale for scale in self._scales())
        return peak - below, peak + above, np.asarray(abs(tilt) * np.hypot(s.east, s.north))

    def _reach_km(self) -> float:
        """Largest distance of the patch from the centre in the direction of the tilt; half the Earth's circumference if unlimited."""
        radius = RE_KM + self.height_km
        if self.length_km is None or self.width_km is None:
            return float(np.pi * radius)
        along, across = (0.5 * (size + self.edge_km) / radius for size in (self.length_km, self.width_km))
        if max(along, across) >= 0.5 * np.pi:
            return float(np.pi * radius)
        turn = np.radians(self.tilt_azimuth_deg - self.azimuth_deg)
        # the corner of the patch, seen along the great circle of the tilt
        corner = np.tan(along) * abs(np.cos(turn)) + np.tan(across) / np.cos(along) * abs(np.sin(turn))
        return float(radius * np.arctan(corner))

    def _scales(self) -> tuple[float, float]:
        """Scales of ``sech^2`` below and above the peak."""
        whole = 2.0 * self.thickness_km / SECH2_FWHM
        return whole * self.thickness_below, whole * (1.0 - self.thickness_below)

    def _frame(self, azimuth_deg: float) -> Frame:
        return Frame.at(self.lat_deg, self.lon_deg, azimuth_deg, RE_KM + self.height_km)

    def _height(self, pos: Position, motion: Motion, time_s: float) -> Horizontal:
        """Height of the peak, with the tilt and the billows."""
        value: FloatArray = np.asarray(self.height_km + motion.rise_km_s * time_s)
        east = north = np.asarray(0.0)
        if self.tilt_deg != 0.0:
            s = motion.moved(self._frame(self.tilt_azimuth_deg), time_s).along(pos)
            tilt = np.tan(np.radians(self.tilt_deg))
            value, east, north = value + tilt * s.value, tilt * s.east, tilt * s.north
        if self.billow_amplitude_km != 0.0:
            s = motion.moved(self._frame(self.billow_azimuth_deg), time_s).along(pos)
            k = 2.0 * np.pi / self.billow_wavelength_km
            phase = k * s.value + np.radians(self.billow_phase_deg)
            slope = self.billow_amplitude_km * k * np.cos(phase)
            value = value + self.billow_amplitude_km * np.sin(phase)
            east, north = east + slope * s.east, north + slope * s.north
        return Horizontal(value, east, north)

    def _cover(self, pos: Position, motion: Motion, time_s: float) -> Horizontal:
        """Patch times modulation."""
        zero = np.zeros(pos.alt_km.shape)
        if self.length_km is None and self.width_km is None and self.modulation is None:
            return Horizontal(np.ones(pos.alt_km.shape), zero, zero)
        frame = motion.moved(self._frame(self.azimuth_deg), time_s)
        x, y = frame.along(pos), frame.across(pos)
        value, along, across = (np.ones(zero.shape), zero, zero) if self.modulation is None else self.modulation(x.value, y.value)
        if self.length_km is not None:
            w, dw = window(x.value, self.length_km, self.edge_km)
            value, along, across = value * w, along * w + value * dw, across * w
        if self.width_km is not None:
            w, dw = window(y.value, self.width_km, self.edge_km)
            value, along, across = value * w, along * w, across * w + value * dw
        return Horizontal(value, along * x.east + across * y.east, along * x.north + across * y.north)


__all__ = ["Modulation", "PowerLawSpectrum", "RandomModulation", "SlopingLayer", "SporadicELayer", "WaveModulation"]
