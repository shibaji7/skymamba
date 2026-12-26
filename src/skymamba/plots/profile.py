# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""What a medium holds above one place, against height."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Medium, MediumState, Mode
from ..errors import InputError, MissingInputError
from ..parameters import ParameterSet, default_parameters
from ..physics.appleton_hartree import refractive_index
from ..units import plasma_frequency_hz
from . import _style

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _column(
    medium: Medium, lat_deg: float, lon_deg: float, alt_km: npt.ArrayLike, time_s: float
) -> tuple[FloatArray, MediumState]:
    alt = _style.one_dimensional("alt_km", alt_km, least=2)
    return alt, medium.state(lat_deg, lon_deg, alt, time_s)


def _log_axis(ax: Axes, params: ParameterSet | None) -> None:
    """Logarithmic axis that ends a number of decades below the largest value of all its lines."""
    ax.set_xscale("log")
    data = np.concatenate([np.asarray(line.get_xdata(), dtype=float) for line in ax.get_lines()])
    if (data > 0.0).any():
        top = float(np.nanmax(data))
        decades = (params or default_parameters()).number("profile_plot.decades")
        ax.set_xlim(top / 10.0**decades, top * 2.0)


def _height_axis(ax: Axes, alt: FloatArray) -> None:
    ax.set_ylabel("Height (km)")
    ax.set_ylim(alt[0], alt[-1])


def plot_density_profile(
    medium: Medium,
    lat_deg: float,
    lon_deg: float,
    alt_km: npt.ArrayLike,
    *,
    quantity: str = "density",
    time_s: float = 0.0,
    label: str | None = None,
    color: str = _style.BLUE,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Electron density (logarithmic axis), or plasma frequency, against height.

    Heights without density, or outside the medium, are gaps.

    Parameters
    ----------
    quantity : str
        ``"density"`` in m^-3 or ``"plasma_frequency"`` in MHz.
    label : str, optional
        Name for a legend, when several media share the axes. Give each its own ``color``.
    """
    _style.choice("quantity", quantity, ("density", "plasma_frequency"))
    alt, state = _column(medium, lat_deg, lon_deg, alt_km, time_s)
    ax = _style.axes(ax)
    ne = np.where(state.ne_m3 > 0.0, state.ne_m3, np.nan)
    ax.plot(ne if quantity == "density" else plasma_frequency_hz(ne) / 1e6, alt, color=color, label=label)
    if quantity == "density":
        _log_axis(ax, params)
        ax.set_xlabel("Electron density (m$^{-3}$)")
    else:
        ax.set_xlim(left=0.0)
        ax.set_xlabel("Plasma frequency (MHz)")
    _height_axis(ax, alt)
    return ax


def plot_collision_profile(
    medium: Medium,
    lat_deg: float,
    lon_deg: float,
    alt_km: npt.ArrayLike,
    *,
    time_s: float = 0.0,
    label: str | None = None,
    color: str = _style.BLUE,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Electron collision frequency for momentum transfer against height, on a logarithmic axis."""
    alt, state = _column(medium, lat_deg, lon_deg, alt_km, time_s)
    if state.nu_hz is None:
        raise MissingInputError("this medium has no collision frequency (nu_hz)")
    ax = _style.axes(ax)
    ax.plot(np.where(state.nu_hz > 0.0, state.nu_hz, np.nan), alt, color=color, label=label)
    _log_axis(ax, params)
    ax.set_xlabel("Collision frequency (s$^{-1}$)")
    _height_axis(ax, alt)
    return ax


def plot_index_profile(
    medium: Medium,
    lat_deg: float,
    lon_deg: float,
    alt_km: npt.ArrayLike,
    freq_hz: float,
    *,
    modes: Sequence[Mode] = (Mode.O, Mode.X),
    elevation_deg: float = 90.0,
    azimuth_deg: float = 0.0,
    time_s: float = 0.0,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Real part of the refractive index of each mode against height (Appleton-Hartree).

    Parameters
    ----------
    freq_hz : float
        Wave frequency, Hz.
    elevation_deg, azimuth_deg : float
        Direction of the wave normal, the same at every height. The default is straight up.

    Notes
    -----
    Collisions are included if the medium has them. The labels O and X follow `skymamba.physics.appleton_hartree`: above X = 1 the line of
    the X mode is the Z mode, which a wave from the ground does not normally reach. The axis ends at ``profile_plot.max_index`` at most, so
    a line may leave it near a resonance.
    """
    modes = [Mode(m) for m in modes]
    if not modes:
        raise InputError("modes is empty")
    alt, state = _column(medium, lat_deg, lon_deg, alt_km, time_s)
    plasma: dict[str, Any] = {"nu_hz": 0.0 if state.nu_hz is None else state.nu_hz}
    if any(m is not Mode.ISOTROPIC for m in modes):
        if state.b_t is None:
            raise MissingInputError(
                "O and X modes need a magnetic field (b_t), which this medium does not have; or ask for Mode.ISOTROPIC"
            )
        plasma |= _field(state.b_t, elevation_deg, azimuth_deg)
    ax, largest = _style.axes(ax), 1.0
    for mode in modes:
        n = refractive_index(freq_hz, state.ne_m3, mode=mode, **plasma).real
        n = np.where(np.isfinite(n), n, np.nan)
        largest = max(largest, float(np.nanmax(n, initial=1.0)))
        mark = _style.MODES[mode]
        ax.plot(n, alt, color=mark.color, linestyle=mark.line, label=mark.label)
    ax.set_xlim(0.0, min(1.05 * largest, (params or default_parameters()).number("profile_plot.max_index")))
    ax.set_xlabel(f"Refractive index at {freq_hz / 1e6:g} MHz (real part)")
    _height_axis(ax, alt)
    if len(modes) > 1:
        ax.legend(frameon=False)
    return ax


def _field(b_t: FloatArray, elevation_deg: float, azimuth_deg: float) -> dict[str, FloatArray]:
    """Strength of the magnetic field, and its angle to the wave normal."""
    up, around = np.radians(elevation_deg), np.radians(azimuth_deg)
    normal = np.array([np.cos(up) * np.sin(around), np.cos(up) * np.cos(around), np.sin(up)])
    along, across = b_t @ normal, np.linalg.norm(np.cross(b_t, normal), axis=-1)
    return {"b_t": np.linalg.norm(b_t, axis=-1), "theta_deg": np.degrees(np.arctan2(across, along))}


def plot_profiles(
    medium: Medium,
    lat_deg: float,
    lon_deg: float,
    alt_km: npt.ArrayLike,
    freq_hz: float,
    *,
    modes: Sequence[Mode] = (Mode.O, Mode.X),
    time_s: float = 0.0,
    axes: Sequence[Axes] | None = None,
    params: ParameterSet | None = None,
) -> list[Axes]:
    """Density, collision frequency and refractive index side by side with one height axis.

    ``axes`` are three axes of your own. The three plots are also functions of their own, for a medium that lacks one of them.
    """
    if axes is None:
        axes = _style.pyplot().subplots(1, 3, sharey=True, layout="constrained")[1]
    axes = list(axes)
    if len(axes) != 3:  # noqa: PLR2004
        raise InputError(f"plot_profiles needs three axes, got {len(axes)}")
    plot_density_profile(medium, lat_deg, lon_deg, alt_km, time_s=time_s, ax=axes[0], params=params)
    plot_collision_profile(medium, lat_deg, lon_deg, alt_km, time_s=time_s, ax=axes[1], params=params)
    plot_index_profile(medium, lat_deg, lon_deg, alt_km, freq_hz, modes=modes, time_s=time_s, ax=axes[2], params=params)
    for ax in axes[1:]:
        ax.set_ylabel("")
    return axes


__all__ = ["plot_collision_profile", "plot_density_profile", "plot_index_profile", "plot_profiles"]
