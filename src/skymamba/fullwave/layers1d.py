# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Exact (full-wave) reflection and transmission of a horizontally layered ionosphere, one frequency at a time.

A plane wave comes from free space below ``z_m[0]`` at an angle of incidence from the vertical and leaves into free space above ``z_m[-1]``.
The density, collision frequency and magnetic field are linear between the heights given; a height given twice is a jump. This is the
only approximation of the profile: sample a smooth layer so finely that straight lines describe it (error of the density h^2/8 times its
second derivative).

**Amplitudes.** Perpendicular: :math:`E_y`, across the plane of incidence. Parallel: :math:`Z_0 H_y`, so a wave of amplitude 1 has an
electric field of 1 in the plane of incidence, with :math:`E_x` of the sign of its vertical direction of travel. These are the
definitions of Budden (1985, The Propagation of Radio Waves, from memory). At vertical incidence the two reflection coefficients of an
isotropic layer are therefore equal and opposite. The reflected wave is taken at ``z_m[0]``, the transmitted wave at ``z_m[-1]``, both
relative to the incident wave at ``z_m[0]`` (and at the same x).

**Method.** Fourth-order Magnus steps, halved until each meets ``layers1d.step_tolerance``, joined as scattering matrices, which stay
accurate through evanescent regions of any thickness.

**Resonance.** Where the vertical permittivity passes through zero, a wave with a vertical electric field gives energy to the
plasma even in the limit of no collisions. Without collisions the equations are singular there and the solver refuses.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import EPS0_F_M, MU0_H_M
from ..contracts import ComplexArray, FloatArray, WaveField
from ..errors import InputError
from ..parameters import ParameterSet, default_parameters
from ._plasma import permittivity
from ._profile import Profile, VerticalProfile, make_profile, vertical_profile
from ._scattering import Scattering, join_all, running_join, upside_down
from ._steps import Steps, Wave, solve_layer, vertical_field_row

Z0_OHM = float(np.sqrt(MU0_H_M / EPS0_F_M))
"""Impedance of free space."""
_GRAZING_DEG = 90.0


class Polarisation(enum.StrEnum):
    """Electric field of the incident wave relative to the plane of incidence."""

    PERPENDICULAR = "perpendicular"
    PARALLEL = "parallel"


@dataclass(frozen=True)
class LayerResponse:
    """Reflection and transmission of one polarisation, arrays in the shape of ``freq_hz``."""

    freq_hz: FloatArray
    incidence_deg: float
    polarisation: Polarisation
    reflection: ComplexArray
    """Reflected amplitude at ``z_m[0]`` for unit incident amplitude there."""
    transmission: ComplexArray
    """Transmitted amplitude at ``z_m[-1]`` for unit incident amplitude at ``z_m[0]``."""
    error: FloatArray
    """Estimated error of the amplitudes from the finite steps (rounding and the sampling of the profile are not in it)."""

    @property
    def reflected_power(self) -> FloatArray:
        """Part of the incident power that is reflected."""
        return np.asarray(np.abs(self.reflection) ** 2)

    @property
    def transmitted_power(self) -> FloatArray:
        """Part of the incident power that is transmitted."""
        return np.asarray(np.abs(self.transmission) ** 2)

    @property
    def absorbed_power(self) -> FloatArray:
        """Part of the incident power that is absorbed (by difference)."""
        return np.asarray(1.0 - self.reflected_power - self.transmitted_power)


@dataclass(frozen=True)
class MagnetisedLayerResponse:
    """Reflection and transmission matrices, ``S + (2, 2)`` with ``S`` the shape of ``freq_hz``.

    Element ``[..., i, j]`` is the outgoing amplitude i for unit incident amplitude j; 0 is perpendicular and 1 parallel.
    """

    freq_hz: FloatArray
    incidence_deg: float
    azimuth_deg: float
    reflection: ComplexArray
    transmission: ComplexArray
    error: FloatArray
    """Estimated error of the amplitudes from the finite steps, shape ``S``."""

    @property
    def reflected_power(self) -> FloatArray:
        """Part of the power reflected into i for an incident wave j."""
        return np.asarray(np.abs(self.reflection) ** 2)

    @property
    def transmitted_power(self) -> FloatArray:
        """Part of the power transmitted into i for an incident wave j."""
        return np.asarray(np.abs(self.transmission) ** 2)

    @property
    def absorbed_power(self) -> FloatArray:
        """Part of the power absorbed for an incident wave j, ``S + (2,)`` (by difference)."""
        return np.asarray(1.0 - self.reflected_power.sum(axis=-2) - self.transmitted_power.sum(axis=-2))


def _wave_inputs(freq_hz: npt.ArrayLike, incidence_deg: float) -> FloatArray:
    f = np.asarray(freq_hz, dtype=float)
    if not np.isfinite(f).all() or (f <= 0).any() or f.size == 0:
        raise InputError("freq_hz must be positive")
    if not 0.0 <= incidence_deg < _GRAZING_DEG:
        raise InputError(f"incidence_deg must be from 0 (vertical) to below 90, got {incidence_deg}")
    return f


def _steps(p: Profile, wave: Wave, params: ParameterSet | None, *, parallel: bool = False) -> Steps:
    q = params or default_parameters()
    return solve_layer(p, wave, q.number("layers1d.step_tolerance"), q.number("layers1d.max_steps"), parallel=parallel)


def _sweep(
    p: Profile, freq: FloatArray, incidence_deg: float, params: ParameterSet | None, *, parallel: bool = False
) -> tuple[ComplexArray, ComplexArray, FloatArray]:
    """Reflection, transmission and error at every frequency."""
    r, t, err = [], [], []
    for f in freq.ravel():
        steps = _steps(p, Wave.at(float(f), incidence_deg), params, parallel=parallel)
        whole = join_all(steps.s)
        r.append(whole.r[0])
        t.append(whole.t[0])
        err.append(steps.error)
    shape = (*freq.shape, *r[0].shape)
    return np.reshape(r, shape), np.reshape(t, shape), np.reshape(err, freq.shape)


def reflection_transmission(
    z_m: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    freq_hz: npt.ArrayLike,
    *,
    incidence_deg: float,
    nu_hz: npt.ArrayLike | None = None,
    polarisation: Polarisation | str = Polarisation.PERPENDICULAR,
    params: ParameterSet | None = None,
) -> LayerResponse:
    """Reflection and transmission of a layer without a magnetic field.

    Parameters
    ----------
    z_m : array_like
        ``n`` heights, m, increasing; a height given twice marks a jump.
    ne_m3 : array_like
        Electron density at the heights, m^-3 (one value: a uniform slab).
    freq_hz : array_like
        Wave frequency or frequencies, Hz.
    incidence_deg : float
        Angle between the wave normal below the layer and the vertical, 0 to below 90 degrees.
    nu_hz : array_like, optional
        Electron collision frequency at the heights, s^-1. None: no collisions.
    polarisation : Polarisation or str
        Electric field ``"perpendicular"`` or ``"parallel"`` to the plane of incidence.
    params : ParameterSet, optional
        Settings ``layers1d.*``.

    Returns
    -------
    LayerResponse
        Amplitudes as defined at the top of this module.

    Raises
    ------
    InputError
        For parallel polarisation at oblique incidence when a layer without collisions passes through X = 1.
    ConvergenceError
        When the accuracy cannot be reached within ``layers1d.max_steps``.
    """
    freq = _wave_inputs(freq_hz, incidence_deg)
    pol = Polarisation(polarisation)
    r, t, err = _sweep(make_profile(z_m, ne_m3, nu_hz), freq, incidence_deg, params, parallel=pol is Polarisation.PARALLEL)
    return LayerResponse(freq, incidence_deg, pol, r[..., 0, 0], t[..., 0, 0], err)


def reflection_transmission_magnetised(
    z_m: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    freq_hz: npt.ArrayLike,
    *,
    b_enu_t: npt.ArrayLike,
    incidence_deg: float,
    azimuth_deg: float = 90.0,
    nu_hz: npt.ArrayLike | None = None,
    params: ParameterSet | None = None,
) -> MagnetisedLayerResponse:
    """Reflection and transmission of a layer in a magnetic field, with conversion between the polarisations.

    Parameters are those of `reflection_transmission`, and

    Parameters
    ----------
    b_enu_t : array_like
        Magnetic field (east, north, up), tesla: ``(3,)``, or ``(n, 3)`` with one vector for each height.
    azimuth_deg : float
        Horizontal direction in which the incident wave travels, degrees clockwise from north.

    Returns
    -------
    MagnetisedLayerResponse
        Amplitudes as defined at the top of this module.
    """
    freq = _wave_inputs(freq_hz, incidence_deg)
    r, t, err = _sweep(make_profile(z_m, ne_m3, nu_hz, b_enu_t, azimuth_deg), freq, incidence_deg, params)
    return MagnetisedLayerResponse(freq, incidence_deg, azimuth_deg, r, t, err)


def _inside(steps: Steps, n: int, incident: ComplexArray) -> ComplexArray:
    """State (Ex, Ey, hx, hy) at each of the ``n`` heights."""
    m = incident.size
    count = np.searchsorted(steps.segment, np.arange(n))  # steps below each height
    empty = Scattering(
        *(np.asarray(a, dtype=np.complex128)[None] for a in (np.zeros((m, m)), np.eye(m), np.zeros((m, m)), np.eye(m)))
    )
    below, above = (
        Scattering(*(np.concatenate([e, a]) for e, a in zip(empty, running_join(s), strict=True)))
        for s in (steps.s, upside_down(steps.s))
    )
    low, r_high = below.take(count), above.r_top[steps.segment.size - count]
    up = np.linalg.solve(np.eye(m) - low.r_top @ r_high, low.t @ incident[:, None])
    return np.asarray(np.concatenate([up, r_high @ up], axis=1)[..., 0] @ steps.basis.T)


def layer_field(
    z_m: npt.ArrayLike,
    ne_m3: npt.ArrayLike,
    freq_hz: float,
    *,
    incidence_deg: float,
    nu_hz: npt.ArrayLike | None = None,
    b_enu_t: npt.ArrayLike | None = None,
    azimuth_deg: float = 90.0,
    incident: tuple[complex, complex] = (1.0, 0.0),
    params: ParameterSet | None = None,
) -> WaveField:
    """Electric and magnetic field at the heights ``z_m``, on the vertical line x = 0.

    Parameters are those of `reflection_transmission_magnetised`; without ``b_enu_t`` the layer is isotropic, and

    Parameters
    ----------
    incident : tuple of complex
        Amplitudes of the incident wave at ``z_m[0]``, V/m: (perpendicular, parallel).

    Returns
    -------
    WaveField
        Total field. At the two ends and at a jump the vertical electric field is the one inside the layer, for the density given there.
    """
    f = float(_wave_inputs(np.asarray(freq_hz, dtype=float).reshape(()), incidence_deg))
    p = make_profile(z_m, ne_m3, nu_hz, (0.0, 0.0, 0.0) if b_enu_t is None else b_enu_t, azimuth_deg)
    assert p.b_xyz_t is not None
    wave = Wave.at(f, incidence_deg)
    steps = _steps(p, wave, params)
    state = _inside(steps, p.z_m.size, np.asarray(incident, dtype=np.complex128))
    ez = np.sum(vertical_field_row(permittivity(f, p.ne_m3, p.nu_hz, p.b_xyz_t), wave.s) * state, axis=1)
    e = np.stack([state[:, 0], state[:, 1], ez], axis=1)
    h = np.stack([state[:, 2], state[:, 3], wave.s * state[:, 1]], axis=1) / Z0_OHM
    meta = {"incidence_deg": incidence_deg, "incident_v_m": incident, "error": steps.error}
    return WaveField(f, np.zeros(p.z_m.size), p.z_m / 1.0e3, e, h, azimuth_deg=azimuth_deg, meta=meta)


__all__ = [
    "LayerResponse",
    "MagnetisedLayerResponse",
    "Polarisation",
    "VerticalProfile",
    "layer_field",
    "reflection_transmission",
    "reflection_transmission_magnetised",
    "vertical_profile",
]
