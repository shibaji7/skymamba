# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Scintillation of a wave that passes the irregularities of a medium, by phase screens in a vertical plane.

.. code-block:: python

    bubble = PlasmaBubble(lon_deg=0.0)
    walls = IrregularityField.in_bubble(bubble, seed=1, rms=0.2)
    background = ChapmanLayer(peak_ne_m3=2e11, peak_km=350.0)
    plane = VerticalPlane(0.0, 0.0, 90.0, width_km=200.0, bottom_km=200.0, top_km=600.0, dx_km=0.05, dz_km=0.2)
    cut = plane.sample(PerturbedMedium(background, [bubble, walls]))
    ground = [propagate_cut(cut, f) for f in (150e6, 250e6)]
    ensemble = ensemble_s4(lambda seed: PerturbedMedium(background, [bubble, walls.reseeded(seed)]), plane, 150e6, range(20))

The walls of a bubble bend the wave. The spacing must follow the phase there, which can ask for less than the irregularities do; the
warning is that a part of the power is beyond some angle.

What is assumed
---------------
- A plane wave that travels vertically. A satellite that is not much higher than the layer sends a wave that is curved there.
- Two dimensions: nothing changes across the plane. This fits irregularities that are long along the magnetic field if the plane is across
  the field; in a plane along the field they hardly vary, and the scattering out of the plane is missed.
- One polarisation, no magnetic field, no collisions, and nothing is scattered backwards (`skymamba.fullwave.phase_screen`).

Edges of the window
-------------------
The screens treat the window as periodic. On both sides the density is therefore blended into its mean over the window at each height, so
that the two ends match and no power is lost. What waves from the blended parts can reach is left out of the indices.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.integrate import trapezoid

from ..constants import C_M_S
from ..contracts import ComplexArray, FloatArray, Medium
from ..errors import AccuracyWarning, GridError, InputError, ValidityWarning
from ..fullwave.phase_screen import multiple_screens, thin_screen
from ..parameters import ParameterSet, default_parameters
from ..units import plasma_frequency_hz
from .drift import frozen_flow
from .indices import decorrelation_length, interior, s4_index, sigma_phi_rad
from .plane import DensityCut, VerticalPlane
from .weak import fresnel_scale_km

Method = Literal["multiple", "thin"]
_METHODS = ("multiple", "thin")
_ROUNDING = 1.0e-24  # squares smaller than this part of the largest are rounding


@dataclass(frozen=True)
class GroundField:
    """Field on a horizontal line at the receiver, for a plane wave of 1 V/m above (or below) the irregularities.

    The indices use only the part ``usable`` of the window.
    """

    freq_hz: float
    receiver_km: float
    x_km: FloatArray
    """All positions of the window."""
    field_v_m: ComplexArray
    """Complex field at all of them, for exp(+i omega t)."""
    usable: slice
    """Points that the blended sides of the window do not reach."""
    distance_km: float
    """From the receiver to the irregularities: to the mean height of the variance of the density."""
    params: ParameterSet
    """Settings of the run, used for the indices too."""

    @property
    def spacing_m(self) -> float:
        """Distance between points, m."""
        return float((self.x_km[-1] - self.x_km[0]) / (self.x_km.size - 1) * 1e3)

    @property
    def usable_field_v_m(self) -> ComplexArray:
        """Field on the usable part."""
        return self.field_v_m[self.usable]

    @property
    def s4(self) -> float:
        """See `skymamba.scintillation.indices.s4_index`."""
        return s4_index(self.usable_field_v_m)

    def sigma_phi_rad(self, *, cutoff_per_km: float | None) -> float:
        """Standard deviation of the phase; None: not detrended. See `skymamba.scintillation.indices.sigma_phi_rad`.

        A receiver that filters at ``f`` Hz sees the cut-off ``1000 f / speed`` per km, with the speed of the pattern in m/s.
        """
        return sigma_phi_rad(self.usable_field_v_m, self.spacing_m / 1e3, cutoff=cutoff_per_km, params=self.params)

    @property
    def decorrelation_km(self) -> float:
        """Decorrelation distance of the intensity. See `skymamba.scintillation.indices.decorrelation_length`."""
        return decorrelation_length(np.abs(self.usable_field_v_m) ** 2, self.spacing_m / 1e3, params=self.params)

    def time_series(self, speed_m_s: float) -> tuple[FloatArray, ComplexArray]:
        """Times in s, and the field, as the usable part moves over a receiver. See `skymamba.scintillation.drift.frozen_flow`."""
        return frozen_flow(self.x_km[self.usable] * 1e3, self.usable_field_v_m, speed_m_s)


def _blended(ne: FloatArray, fraction: float) -> tuple[FloatArray, int]:
    """Density that goes over into its mean on both sides, and the number of points changed on each."""
    if not 0 <= fraction < 0.5:  # noqa: PLR2004
        raise InputError("scintillation.blend_fraction must be from 0 to below 0.5")
    n = ne.shape[1]
    strip = int(np.ceil(fraction * n))
    s = np.minimum((np.minimum(np.arange(n), np.arange(n)[::-1]) + 0.5) / max(strip, 1), 1.0)
    keep = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
    mean = ne.mean(axis=1, keepdims=True)
    return mean + keep * (ne - mean), strip


def _middle(cut: DensityCut) -> float:
    """Mean height of the horizontal variance of the density."""
    variance = cut.ne_m3.var(axis=1)
    if float(np.max(variance)) <= _ROUNDING * max(float(np.max(cut.ne_m3)), 1.0) ** 2:
        return float(0.5 * (cut.z_km[0] + cut.z_km[-1]))
    return float(trapezoid(variance * cut.z_km, cut.z_km) / trapezoid(variance, cut.z_km))


def _check_sampling(cut: DensityCut, freq_hz: float, distance_km: float, usable_km: float, q: ParameterSet) -> None:
    dx = (cut.x_km[-1] - cut.x_km[0]) / (cut.x_km.size - 1)
    found = []
    fresnel = fresnel_scale_km(freq_hz, distance_km)
    if dx * q.number("scintillation.points_per_fresnel_scale") > fresnel * (1 + 1e-9):
        found.append(f"dx = {dx:.3g} km is coarse for the Fresnel scale of {fresnel:.3g} km")
    if cut.inner_km is not None:
        if dx * q.number("scintillation.points_per_inner_scale") > cut.inner_km * (1 + 1e-9):
            found.append(f"dx = {dx:.3g} km is coarse for the inner scale of {cut.inner_km:.3g} km")
        dz = float(np.max(np.diff(cut.z_km)))
        if dz * q.number("scintillation.heights_per_inner_scale") > cut.inner_km * (1 + 1e-9):
            found.append(f"dz = {dz:.3g} km is coarse for the inner scale of {cut.inner_km:.3g} km")
    if cut.outer_km is not None and usable_km < q.number("scintillation.min_outer_scales") * cut.outer_km:
        found.append(f"the usable width of {usable_km:.3g} km is short for the outer scale of {cut.outer_km:.3g} km")
    if found:
        warnings.warn("; ".join(found), AccuracyWarning, stacklevel=3)


def _thin_phase(ne: FloatArray, z_m: FloatArray, freq_hz: float) -> FloatArray:
    """Phase of all heights together, from the full refractive index, without its mean over x."""
    x = (plasma_frequency_hz(ne) / freq_hz) ** 2
    if np.max(x) >= 1:
        raise InputError("the plasma frequency exceeds the wave frequency: the wave is reflected, which phase screens leave out")
    path = trapezoid(np.sqrt(1.0 - x), z_m, axis=0)
    return np.asarray(-2.0 * np.pi * freq_hz / C_M_S * (path - path.mean()))


def _reach_km(field: ComplexArray, dx_km: float, freq_hz: float, left_out: float) -> float:
    """Sideways distance per km of height of the waves that hold the scattered power, all but the part ``left_out``."""
    scattered = field - field.mean()
    if np.sum(np.abs(scattered) ** 2) <= _ROUNDING * np.sum(np.abs(field) ** 2):
        return 0.0
    power = np.abs(np.fft.fft(scattered)) ** 2
    sine = np.abs(np.fft.fftfreq(field.size, dx_km * 1e3)) * C_M_S / freq_hz
    order = np.argsort(sine)
    total = np.cumsum(power[order])
    steepest = min(float(sine[order][np.searchsorted(total, (1.0 - left_out) * total[-1])]), 0.99)
    return steepest / float(np.sqrt(1.0 - steepest**2))


def propagate_cut(
    cut: DensityCut,
    freq_hz: float,
    *,
    receiver_km: float = 0.0,
    method: Method = "multiple",
    params: ParameterSet | None = None,
) -> GroundField:
    """Send a vertical plane wave through a cut and on to the receiver.

    Parameters
    ----------
    cut : DensityCut
        From `VerticalPlane.sample`. One cut serves any number of frequencies.
    freq_hz : float
        Wave frequency, above the plasma frequency everywhere.
    receiver_km : float
        Height of the receiver. Below the cut: the wave comes from above, as from a satellite. Above the cut: it comes from below.
    method : {"multiple", "thin"}
        ``"multiple"``: a screen between each two heights. ``"thin"``: all electrons in one screen at the mean height of the variance of the
        density; faster, and good when the layer is thin compared with the distance.
    params : ParameterSet, optional
        Settings ``scintillation.*`` and ``phase_screen.*``. ``phase_screen.edge_fraction`` is not used: the window is periodic here.

    Returns
    -------
    GroundField
        Field and indices at the receiver.
    """
    if method not in _METHODS:
        raise InputError(f"method must be one of {', '.join(_METHODS)}, got {method!r}")
    if not 0 < freq_hz < np.inf:
        raise InputError("freq_hz must be positive")
    bottom, top = float(cut.z_km[0]), float(cut.z_km[-1])
    from_above = receiver_km <= bottom
    if not (0 <= receiver_km < np.inf) or (not from_above and receiver_km < top):
        raise InputError(f"receiver_km must be from 0 to {bottom:g}, or at least {top:g}: outside the cut")
    q = params or default_parameters()
    periodic = q.with_overrides({"phase_screen.edge_fraction": 0.0})
    x_m = cut.x_km * 1e3
    ne, strip = _blended(cut.ne_m3, q.number("scintillation.blend_fraction"))
    height = _middle(cut)
    if method == "multiple":
        z, ordered = (top - cut.z_km[::-1], ne[::-1]) if from_above else (cut.z_km - bottom, ne)
        leaving = multiple_screens(x_m, z * 1e3, ordered, freq_hz, params=periodic).field_v_m
        gap = bottom - receiver_km if from_above else receiver_km - top
    else:
        leaving = thin_screen(x_m, _thin_phase(ne, cut.z_km * 1e3, freq_hz), freq_hz, 0.0, params=periodic).field_v_m
        gap = abs(height - receiver_km)
    peak = float(np.max(np.abs(leaving) ** 2))
    if peak > q.number("scintillation.max_exit_intensity"):
        warnings.warn(
            f"the irregularities focus the wave inside the layer, to {peak:.2g} times the mean intensity: the split step is off",
            ValidityWarning,
            stacklevel=2,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AccuracyWarning)  # free space does not change the angles: it was said above
        field = thin_screen(x_m, 0.0, freq_hz, gap * 1e3, field=leaving, params=periodic).field_v_m

    dx = float((cut.x_km[-1] - cut.x_km[0]) / (cut.x_km.size - 1))
    farthest = top - receiver_km if from_above else receiver_km - bottom
    margin = max(
        farthest * _reach_km(leaving, dx, freq_hz, q.number("scintillation.edge_scattered_power")),
        q.number("scintillation.edge_fresnel_scales") * fresnel_scale_km(freq_hz, farthest),
    )
    try:
        usable = interior(cut.x_km.size, dx, strip * dx + margin)
    except GridError as e:
        raise GridError(
            f"the window of {cut.x_km.size * dx:.4g} km is too narrow: waves from its sides reach {margin:.3g} km inwards"
        ) from e
    distance = abs(height - receiver_km)
    _check_sampling(cut, freq_hz, distance, (usable.stop - usable.start) * dx, q)
    return GroundField(float(freq_hz), float(receiver_km), cut.x_km, field, usable, distance, q)


@dataclass(frozen=True)
class EnsembleS4:
    """S4 of many seeds."""

    freq_hz: FloatArray
    """``(f,)``."""
    seeds: tuple[int, ...]
    s4: FloatArray
    """One value for each seed and frequency, ``(seeds, f)``."""

    @property
    def mean(self) -> FloatArray:
        """Mean over the seeds, ``(f,)``."""
        return np.asarray(self.s4.mean(axis=0))

    @property
    def standard_error(self) -> FloatArray:
        """Standard error of `mean`: the standard deviation over the seeds divided by the root of their number."""
        return _error(self.s4)

    @property
    def rms(self) -> FloatArray:
        """Root of the mean of S4 squared. **Compare this one with the weak-scatter theory**, which gives a variance; the mean is lower."""
        return np.asarray(np.sqrt(np.mean(self.s4**2, axis=0)))

    @property
    def rms_standard_error(self) -> FloatArray:
        """Standard error of `rms`, to first order."""
        return np.asarray(_error(self.s4**2) / (2.0 * np.where(self.rms > 0, self.rms, 1.0)))


def _error(values: FloatArray) -> FloatArray:
    return np.asarray(values.std(axis=0, ddof=1) / np.sqrt(values.shape[0]))


def ensemble_s4(
    medium_of_seed: Callable[[int], Medium],
    plane: VerticalPlane,
    freq_hz: npt.ArrayLike,
    seeds: Iterable[int],
    *,
    receiver_km: float = 0.0,
    method: Method = "multiple",
    params: ParameterSet | None = None,
) -> EnsembleS4:
    """S4 for many members of an ensemble of media, one after the other.

    Parameters
    ----------
    medium_of_seed : callable
        Gives the medium for a seed, for example with `IrregularityField.reseeded`. Different seeds must give independent media.
    plane : VerticalPlane
        Where the media are cut.
    freq_hz : float or array_like
        One frequency or several; all use the same cuts.
    seeds : iterable of int
        At least two different ones.
    receiver_km, method, params
        As in `propagate_cut`.
    """
    chosen = tuple(int(s) for s in seeds)
    if len(chosen) < 2 or len(set(chosen)) < len(chosen):  # noqa: PLR2004
        raise InputError("seeds must hold at least two values, all different")
    freq = np.atleast_1d(np.asarray(freq_hz, dtype=float))
    if freq.ndim != 1 or freq.size == 0:
        raise InputError("freq_hz must be one frequency or a list of them")
    s4 = np.empty((len(chosen), freq.size))
    for i, seed in enumerate(chosen):
        cut = plane.sample(medium_of_seed(seed))
        s4[i] = [propagate_cut(cut, float(f), receiver_km=receiver_km, method=method, params=params).s4 for f in freq]
    return EnsembleS4(freq, chosen, s4)


__all__ = ["EnsembleS4", "GroundField", "Method", "ensemble_s4", "propagate_cut"]
