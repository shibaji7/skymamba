# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Fields of the full-wave solvers: a window in height and distance, and quantities along a line on the ground."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray
from ..errors import InputError
from ..parameters import ParameterSet, default_parameters
from . import _style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

PARTS = ("amplitude", "intensity", "intensity_db", "real")
_UNIFORM = 1.0e-6  # largest relative difference between spacings
_INCIDENT = "relative to the incident wave"
_LINES = (("-", _style.BLUE), ((0, (4, 2)), _style.VERMILION), ((0, (1, 1.2)), _style.GREEN))


def _part(field: npt.NDArray[Any], part: str, unit: str | None) -> tuple[FloatArray, str]:
    """Quantity to draw, and its label. Decibels without a unit are relative to 1, else to the largest value."""
    size = np.abs(field)
    if part == "amplitude":
        return size, f"Amplitude ({unit})" if unit else f"Amplitude {_INCIDENT}"
    if part == "real":
        return np.real(field), f"Field, real part ({unit})" if unit else f"Real part {_INCIDENT}"
    if part == "intensity":
        return size**2, f"Squared amplitude (({unit})$^2$)" if unit else f"Intensity {_INCIDENT}"
    largest = float(np.nanmax(size, initial=0.0)) if unit else 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 20.0 * np.log10(size / largest)
    return db, "Intensity relative to the largest (dB)" if unit else f"Intensity {_INCIDENT} (dB)"


def plot_field(
    x_km: npt.ArrayLike,
    z_km: npt.ArrayLike,
    field: npt.ArrayLike,
    *,
    part: str = "amplitude",
    unit: str | None = "V/m",
    length_unit: str = "km",
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw one component of a complex field on a grid of distance and height.

    Parameters
    ----------
    x_km, z_km : array_like
        Axes of the grid, increasing.
    field : array_like
        Complex, shape (heights, distances). NaN is drawn grey.
    part : str
        ``"amplitude"``, ``"intensity"`` (its square), ``"intensity_db"`` or ``"real"`` (the field at one moment, with zero in the middle
        of the colours).
    limits : (float or None, float or None)
        Ends of the colours, in the unit of the colour bar.
    unit : str or None
        Unit of the field. None: the field is relative to the incident wave.
    length_unit : str
        Unit in which ``x_km`` and ``z_km`` are given, for the labels: ``"m"`` for a small window.

    Notes
    -----
    Distance and height have scales of their own: call ``ax.set_aspect("equal")`` for true angles. On an even grid finer than the pixels
    the values are averaged for display; draw a part of the window to see single fringes.
    """
    _style.choice("part", part, PARTS)
    x, z = _style.one_dimensional("x_km", x_km, least=2), _style.one_dimensional("z_km", z_km, least=2)
    u = np.asarray(field)
    if u.shape != (z.size, x.size):
        raise InputError(f"field has shape {u.shape}, expected (heights, distances) = {(z.size, x.size)}")
    values, label = _part(u, part, unit)
    signed, high = part == "real", limits[1]
    if part == "intensity_db":
        top = float(np.nanmax(values, initial=-np.inf))
        high = high if high is not None else (top if np.isfinite(top) else 0.0)
        low = limits[0] if limits[0] is not None else high - (params or default_parameters()).number("field_plot.floor_db")
        values = np.where(values < low, low, values)
    elif signed:
        high = high if high is not None else float(np.nanmax(np.abs(values), initial=0.0)) or 1.0
        low = limits[0] if limits[0] is not None else -high
    else:
        low = limits[0] if limits[0] is not None else 0.0
    ax = _style.axes(ax)
    look: dict[str, Any] = {"vmin": low, "vmax": high, "cmap": cmap or (_style.diverging() if signed else _style.sequential())}
    shown = np.ma.masked_invalid(values)
    xe, ze = _style.edges(x), _style.edges(z)
    if all(np.ptp(np.diff(a)) <= _UNIFORM * np.ptp(a) for a in (x, z)):
        image: Any = ax.imshow(shown, origin="lower", extent=(xe[0], xe[-1], ze[0], ze[-1]), aspect="auto", **look)
    else:
        image = ax.pcolormesh(xe, ze, shown, rasterized=True, **look)
    if colorbar:
        _style.colorbar(ax, image, label)
    ax.set_xlabel(f"Distance ({length_unit})")
    ax.set_ylabel(f"Height ({length_unit})")
    return ax


def plot_along_ground(
    x_km: npt.ArrayLike,
    values: npt.ArrayLike | Mapping[str, npt.ArrayLike],
    *,
    kind: str = "intensity",
    label: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw intensity, power in decibels or the scintillation index S4 along a line on the ground.

    Parameters
    ----------
    x_km : array_like
        Distance along the ground, increasing.
    values : array_like or mapping
        One line, or up to three with their names, for example from two solvers. NaN stays a gap.
    kind : str
        ``"intensity"``: relative to the undisturbed wave, which is drawn as a line at 1; the values are not scaled here. ``"s4"``: the
        scintillation index, which has no unit. ``"power_db"``: power in decibels; the label must say what 0 dB is.
    label : str, optional
        Replaces the label of the vertical axis, for an intensity with a unit. The line at 1 is then left out.
    """
    _style.choice("kind", kind, ("intensity", "s4", "power_db"))
    if kind == "power_db" and not label:
        raise InputError("power in decibels needs a label that says what 0 dB is")
    x = _style.one_dimensional("x_km", x_km, least=2)
    lines = values if isinstance(values, Mapping) else {"": values}
    named = {k: np.asarray(v, dtype=float) for k, v in lines.items()}
    if not 1 <= len(named) <= len(_LINES):
        raise InputError(f"one to {len(_LINES)} lines can be told apart, got {len(named)}")
    if bad := [f"{k or 'values'}: {v.shape}" for k, v in named.items() if v.shape != x.shape]:
        raise InputError(f"every line needs the shape {x.shape} of x_km, got {', '.join(bad)}")
    ax = _style.axes(ax)
    if kind == "intensity" and label is None:
        ax.axhline(1.0, color=_style.SOFT_INK, linewidth=0.8, linestyle=(0, (6, 4)), label="undisturbed (1)", zorder=1.5)
    for (name, v), (line, color) in zip(named.items(), _LINES, strict=False):
        ax.plot(x, v, color=color, linestyle=line, label=name or None)
    ax.set_xlim(x[0], x[-1])
    if kind != "power_db":
        ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Distance along the ground (km)")
    ax.set_ylabel(
        label or ("Intensity relative to undisturbed" if kind == "intensity" else "Scintillation index S$_4$ (no unit)")
    )
    _style.legend_below(ax)
    return ax


__all__ = ["PARTS", "plot_along_ground", "plot_field"]
