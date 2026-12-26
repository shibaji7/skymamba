# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Power of a wave in the scene of `skymamba.plots3d.plot_globe`: on the wall above the path, and on the ground.

Power is given in decibels, and ``zero`` says what 0 dB is, in words for the colour bar: "the beam where it meets the layer", "1 µV/m".
One colour goes from pale to dark, so darker always means stronger. Over the first ``power_plot.fade_db`` above the weakest value drawn the
colour fades in, and the ground stays visible below it. Lines of equal power let the reader take values from the picture.

The functions interpolate the power itself, not its decibels, linearly between the points given. They do not smooth. Power of a rough
layer that is taken at points far apart looks like noise: take the mean over the cells between the points, and say so with the figure.

Every point of the picture is taken back to its place on the wall or on the ground, and coloured with the power there.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray
from ..errors import InputError
from ..optional import optional_import
from ..parameters import ParameterSet, default_parameters
from ..plots import _style
from .globe import GlobeView

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap


_ABOVE_DB = 0.05  # stronger than the end of the colours by this much, and the colour bar ends in an arrow


def power_grid(
    first: tuple[str, npt.ArrayLike], second: tuple[str, npt.ArrayLike], power_db: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The two axes, checked, and the power in decibels, ``(second, first)``."""
    a, b = (_style.one_dimensional(name, values, least=2) for name, values in (first, second))
    if (np.diff(a) <= 0.0).any() or (np.diff(b) <= 0.0).any():
        raise InputError(f"{first[0]} and {second[0]} must increase")
    db = np.asarray(power_db, dtype=float)
    if db.shape != (b.size, a.size):
        raise InputError(f"power_db has shape {db.shape}, expected ({second[0]}, {first[0]}) = {(b.size, a.size)}")
    if np.isposinf(db).any():
        raise InputError("power_db must be below infinity; minus infinity is no power, and NaN is not known")
    return a, b, db


def power_limits(limits: tuple[float | None, float | None], params: ParameterSet) -> tuple[float, float]:
    """Weakest and strongest power of the colours, dB."""
    high = 0.0 if limits[1] is None else float(limits[1])
    low = high - params.number("power_plot.range_db") if limits[0] is None else float(limits[0])
    if not (np.isfinite([low, high]).all() and low < high):
        raise InputError(f"limits must be two finite numbers of dB, the weaker first; got {limits}")
    return low, high


def power_label(zero: str) -> str:
    """Label of the colour bar."""
    if not zero.strip():
        raise InputError("zero must say what 0 dB is, for example '1 µV/m' or 'the beam where it meets the layer'")
    return f"Power (dB); 0 is {zero}"


def _interpolated(a: FloatArray, b: FloatArray, db: FloatArray, at_a: FloatArray, at_b: FloatArray) -> FloatArray:
    """Decibels at places between the points; NaN outside them."""
    from scipy.interpolate import RegularGridInterpolator

    with np.errstate(divide="ignore"):
        power = RegularGridInterpolator((b, a), 10.0 ** (0.1 * db), bounds_error=False)((at_b, at_a))
        return np.asarray(10.0 * np.log10(power))


def _pixels(ax: Axes, x: FloatArray, y: FloatArray, params: ParameterSet) -> tuple[FloatArray, FloatArray]:
    """Middles of square pixels over the part of the drawing that these points take."""
    (left, right), (low, high) = ax.get_xlim(), ax.get_ylim()
    x, y = np.clip(x[np.isfinite(x)], left, right), np.clip(y[np.isfinite(y)], low, high)
    size = (right - left) / params.number("power_plot.pixels")
    if not x.size or min(np.ptp(x), np.ptp(y)) < size:
        raise InputError("the power is outside the scene, or seen from its edge")
    return np.arange(np.min(x), np.max(x), size) + 0.5 * size, np.arange(np.min(y), np.max(y), size) + 0.5 * size


def _draw(
    ax: Axes,
    x: FloatArray,
    y: FloatArray,
    db: FloatArray,
    *,
    zero: str,
    limits: tuple[float | None, float | None],
    lines_db: Sequence[float] | None,
    cmap: str | Colormap | None,
    colorbar: bool,
    zorder: float,
    params: ParameterSet,
) -> Axes:
    label, (low, high) = power_label(zero), power_limits(limits, params)
    colors = optional_import("matplotlib.colors", "plots")
    scale = optional_import("matplotlib.cm", "plots").ScalarMappable(colors.Normalize(low, high), cmap or _style.power_colors())
    shown = np.where(np.isnan(db), -np.inf, db)
    rgba = scale.to_rgba(np.clip(shown, low, high))
    rgba[..., 3] = np.clip((shown - low) / params.number("power_plot.fade_db"), 0.0, 1.0)
    half = 0.5 * (x[1] - x[0])
    frame = {"xlim": ax.get_xlim(), "ylim": ax.get_ylim()}
    extent = (x[0] - half, x[-1] + half, y[0] - half, y[-1] + half)
    ax.imshow(rgba, origin="lower", extent=extent, interpolation="antialiased", zorder=zorder)
    step = params.number("power_plot.line_step_db")
    wanted = np.arange(np.floor(low / step) + 1.0, np.ceil(high / step)) * step if lines_db is None else np.sort(lines_db)
    known: FloatArray = db[np.isfinite(db)]
    weakest, strongest = (float(np.min(known)), float(np.max(known))) if known.size else (low, low)
    levels = [float(v) for v in wanted if weakest < v < strongest]
    if levels:
        widths = np.linspace(0.4, 0.9, len(levels)) if len(levels) > 1 else [0.7]
        look: dict[str, Any] = {"colors": _style.INK, "linewidths": widths, "linestyles": "solid", "alpha": 0.75}
        # no power is far below every line, and what is not known has no line around it
        values = np.ma.masked_invalid(np.where(np.isneginf(db), low - 100.0, db))
        lines = ax.contour(x, y, values, levels=levels, zorder=zorder + 0.05, **look)
        lines.clabel(fmt=lambda v: f"{v:g} dB".replace("-", "−"), fontsize=0.75 * _style.points(1.0), zorder=zorder + 0.06)
    ax.set(**frame)
    if colorbar:
        _style.colorbar_in_a_row(ax, scale, label, "max" if strongest > high + _ABOVE_DB else "neither", steps=(1, 2, 5, 10))
    return ax


def plot_power_on_wall(
    view: GlobeView,
    range_km: npt.ArrayLike,
    alt_km: npt.ArrayLike,
    power_db: npt.ArrayLike,
    *,
    zero: str,
    limits: tuple[float | None, float | None] = (None, None),
    lines_db: Sequence[float] | None = None,
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw power on the wall above the path, over the axes of `plot_globe`.

    Parameters
    ----------
    range_km, alt_km : array_like
        Points along the path and in height, increasing. ``view.places(range_km)`` gives the latitudes and longitudes for a solver.
    power_db : array_like
        Power at these points in decibels, ``(alt_km, range_km)``. Minus infinity is no power. Where it is NaN nothing is drawn.
    zero : str
        What 0 dB is, for the colour bar.
    limits : (float or None, float or None)
        Weakest and strongest power of the colours, dB. By default 0 for the strongest, and ``power_plot.range_db`` less for the weakest.
        Stronger power has the darkest colour, and the colour bar ends in an arrow.
    lines_db : sequence of float, optional
        Values of the lines of equal power. None: one every ``power_plot.line_step_db``. ``()``: no lines.
    colorbar : bool
        False for a second drawing with the same limits, such as the ground below this wall.
    """
    params = params or default_parameters()
    s, h, db = power_grid(("range_km", range_km), ("alt_km", alt_km), power_db)
    edge_s, edge_h = np.linspace(max(s[0], 0.0), min(s[-1], view.range_km), 200), np.clip(h[[0, -1]], 0.0, view.top_km)
    if edge_s[0] >= edge_s[-1] or edge_h[0] >= edge_h[1]:
        raise InputError("the power is outside the wall of the view")
    x, y = _pixels(ax, *view.xy(*view.places(edge_s), edge_h[:, None]), params)
    at_s, at_h = view.on_wall(x, y[:, None])
    inside = (at_s >= 0.0) & (at_s <= view.range_km) & (at_h >= 0.0) & (at_h <= view.top_km)
    found = _interpolated(s, h, db, np.where(inside, at_s, np.nan), np.where(inside, at_h, np.nan))
    look = {"zero": zero, "limits": limits, "lines_db": lines_db, "cmap": cmap, "colorbar": colorbar}
    return _draw(ax, x, y, found, **look, zorder=2.05, params=params)  # type: ignore[arg-type]


def plot_power_on_ground(
    view: GlobeView,
    range_km: npt.ArrayLike,
    right_km: npt.ArrayLike,
    power_db: npt.ArrayLike,
    *,
    zero: str,
    limits: tuple[float | None, float | None] = (None, None),
    lines_db: Sequence[float] | None = None,
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw power on the ground, over the axes of `plot_globe`.

    Parameters
    ----------
    range_km, right_km : array_like
        Points along the path and to its right, increasing. ``view.places(range_km, right_km[:, None])`` gives the latitudes and longitudes
        for a solver.
    power_db : array_like
        Power at these points in decibels, ``(right_km, range_km)``; else as in `plot_power_on_wall`, like all other settings.
    """
    params = params or default_parameters()
    s, w, db = power_grid(("range_km", range_km), ("right_km", right_km), power_db)
    x, y, at_s, at_w = _ground_pixels(view, ax, (s[0], s[-1]), (w[0], w[-1]), params)
    look = {"zero": zero, "limits": limits, "lines_db": lines_db, "cmap": cmap, "colorbar": colorbar}
    return _draw(ax, x, y, _interpolated(s, w, db, at_s, at_w), **look, zorder=1.4, params=params)  # type: ignore[arg-type]


def plot_beam_on_ground(
    view: GlobeView,
    range_km: npt.ArrayLike,
    power_db: npt.ArrayLike,
    *,
    beam_deg: float,
    zero: str,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw power along the path as a strip on the ground, as wide as a beam that starts at the start of the path.

    For power that is known along the path only, as from a solver in a vertical plane. The strip shows where the beam lands. Its width is
    the one given here and not a result, and the power is the same all across it.

    Parameters
    ----------
    range_km : array_like
        Points along the path, increasing.
    power_db : array_like
        Power on the ground at these points in decibels; else as in `plot_power_on_wall`, like all other settings.
    beam_deg : float
        Full width of the beam in azimuth.
    """
    params = params or default_parameters()
    if not 0.0 < beam_deg < 180.0:  # noqa: PLR2004
        raise InputError(f"beam_deg must be above 0 and below 180, got {beam_deg}")
    line = np.asarray(power_db, dtype=float)
    s, _, db = power_grid(("range_km", range_km), ("right_km", [-1.0, 1.0]), np.stack([line, line]))
    # on a sphere the edge of the beam is sin(half) sin(s/R) = sin(w/R) to the right of the path, at the distance s from the start
    half = np.sin(np.radians(0.5 * beam_deg))
    widest = RE_KM * float(np.arcsin(half * np.sin(min(s[-1] / RE_KM, 0.5 * np.pi))))
    x, y, at_s, at_w = _ground_pixels(view, ax, (s[0], s[-1]), (-widest, widest), params)
    start = np.arccos(np.clip(np.cos(at_s / RE_KM) * np.cos(at_w / RE_KM), -1.0, 1.0))
    inside = (np.abs(np.sin(at_w / RE_KM)) <= half * np.sin(start)) & (at_s > 0.0)
    found = _interpolated(s, np.array([-1.0, 1.0]), db, np.where(inside, RE_KM * start, np.nan), np.zeros(at_s.shape))
    look = {"zero": zero, "limits": limits, "lines_db": (), "cmap": cmap, "colorbar": colorbar}
    return _draw(ax, x, y, found, **look, zorder=1.4, params=params)  # type: ignore[arg-type]


def _ground_pixels(
    view: GlobeView, ax: Axes, along: tuple[float, float], across: tuple[float, float], params: ParameterSet
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Pixels of the drawing over a part of the ground, and their places: along the path and to its right, NaN off the ground drawn."""
    s, w = view._ground(params)
    a = np.linspace(max(along[0], s[0]), min(along[1], s[-1]), 200)
    b = np.linspace(max(across[0], float(np.min(w))), min(across[1], float(np.max(w))), 50)
    if a[0] >= a[-1] or b[0] >= b[-1]:
        raise InputError("the power is outside the ground of the view")
    x, y = _pixels(ax, *view.xy(*view.places(a, b[:, None])), params)
    at_s, at_w = view.on_ground(x, y[:, None])
    off = (at_s < s[0]) | (at_s > s[-1]) | (np.abs(at_w) > 0.5 * view.width_km)
    return x, y, np.where(off, np.nan, at_s), np.where(off, np.nan, at_w)


__all__ = ["plot_beam_on_ground", "plot_power_on_ground", "plot_power_on_wall"]
