# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Landing points and maps on plain axes of longitude and latitude.

The axes are not a map projection: one degree of longitude is drawn as long as it is at the middle latitude, without coastlines. Regions
across the date line are drawn in one piece.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from ..absorption import AbsorptionMap
from ..contracts import FloatArray, Mode, RayPath
from ..errors import InputError
from ..optional import optional_import
from ..tools.geo import wrap_longitude_deg
from . import _style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

_FLATTEST = 0.2  # near a pole a degree of longitude is drawn no shorter than this part of a degree of latitude


def _degrees(value: float, positive: str, negative: str) -> str:
    text = f"{abs(value):.6g}°"
    return text if value == 0.0 else text + (positive if value > 0.0 else negative)


def longitude_text(lon_deg: float) -> str:
    """Longitude for a tick label: ``75°W``, also for 285."""
    lon = float(np.round(wrap_longitude_deg(lon_deg), 6))
    return "180°" if abs(lon) == 180.0 else _degrees(lon, "E", "W")  # noqa: PLR2004


def latitude_text(lat_deg: float) -> str:
    """Latitude for a tick label: ``12°S``."""
    return _degrees(float(np.round(lat_deg, 6)), "N", "S")


def _finish(ax: Axes, adjustable: Literal["box", "datalim"]) -> None:
    ticker = optional_import("matplotlib.ticker", "plots")
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    for axis, text, most in ((ax.xaxis, longitude_text, 4), (ax.yaxis, latitude_text, 5)):
        axis.set_major_locator(ticker.MaxNLocator(most, steps=[1, 1.5, 2, 3, 5, 10]))
        axis.set_major_formatter(ticker.FuncFormatter(lambda v, _, text=text: text(v)))
    ax.set_aspect(1.0 / max(float(np.cos(np.radians(np.mean(ax.get_ylim())))), _FLATTEST), adjustable=adjustable)


def _near(lon_deg: npt.ArrayLike, centre_deg: float) -> FloatArray:
    """The same longitudes, within 180 degrees of the centre."""
    return centre_deg + wrap_longitude_deg(np.asarray(lon_deg, dtype=float) - centre_deg)


def plot_map(
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    values: npt.ArrayLike,
    *,
    label: str,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Draw values on a grid of places as coloured cells.

    Parameters
    ----------
    lat_deg, lon_deg : array_like
        Axes of the grid, increasing; longitudes may cross the date line.
    values : array_like
        Shape (latitudes, longitudes). NaN is drawn grey and named in the legend.
    label : str
        What the values are, with their unit.
    limits : (float or None, float or None)
        Ends of the colours, in the unit of the values.
    """
    lat = _style.one_dimensional("lat_deg", lat_deg, least=2)
    lon = _style.one_dimensional("lon_deg", np.unwrap(np.asarray(lon_deg, dtype=float), period=360.0), least=2)
    v = np.asarray(values, dtype=float)
    if v.shape != (lat.size, lon.size):
        raise InputError(f"values has shape {v.shape}, expected (latitudes, longitudes) = {(lat.size, lon.size)}")
    ax = _style.axes(ax, layout="compressed")
    cells = (_style.edges(lon), np.clip(_style.edges(lat), -90.0, 90.0))
    shown = np.ma.masked_invalid(v)
    mesh = ax.pcolormesh(*cells, shown, vmin=limits[0], vmax=limits[1], cmap=cmap or _style.sequential(), rasterized=True)
    if colorbar:
        _style.colorbar(ax, mesh, label)
    _finish(ax, "box")
    if shown.mask.any():
        ax.scatter([], [], marker="s", color=_style.NO_DATA, label="no value")
        _style.legend_below(ax)
    return ax


def plot_absorption_map(result: AbsorptionMap, freq_hz: float | None = None, *, ax: Axes | None = None, **settings: Any) -> Axes:
    """Draw one frequency of an `skymamba.absorption.AbsorptionMap`; ``settings`` go to `plot_map`.

    ``freq_hz`` must be one of the map's frequencies, and may be left out if there is only one.
    """
    if freq_hz is None and result.freq_hz.size == 1:
        freq_hz = float(result.freq_hz[0])
    found = np.flatnonzero(np.isclose(result.freq_hz, np.nan if freq_hz is None else freq_hz, rtol=1e-9))
    if found.size != 1:
        raise InputError(f"freq_hz must be one of {', '.join(f'{f:g}' for f in result.freq_hz)}; got {freq_hz}")
    way = "two ways" if result.two_way else "one way"
    mode = "no magnetic field" if result.mode is Mode.ISOTROPIC else f"{result.mode} mode"
    settings.setdefault("label", f"Vertical absorption at {result.freq_hz[found[0]] / 1e6:g} MHz, {mode}, {way} (dB)")
    return plot_map(result.lat_deg, result.lon_deg, result.total_db[found[0]], ax=ax, **settings)


def plot_landings(
    rays: Sequence[RayPath],
    *,
    values: npt.ArrayLike | None = None,
    label: str | None = None,
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Mark where rays land, and where they start. The legend says how many did not land.

    Parameters
    ----------
    rays : sequence of RayPath
        Rays that did not land are only counted.
    values : array_like, optional
        One value for each of ``rays``, landed or not, for the colour. Without it the colour and the marker give the mode.
    label : str, optional
        What the values are, with their unit; needed with ``values``.
    ax : matplotlib.axes.Axes, optional
        May be the axes of `plot_map`.
    """
    rays = list(rays)
    if not rays:
        raise InputError("there are no rays to draw")
    v = None if values is None else np.asarray(values, dtype=float)
    if v is not None and (v.shape != (len(rays),) or not label):
        raise InputError(f"values needs one number for each of the {len(rays)} rays, and label must say what they are")
    ax = _style.axes(ax)
    drawn = ax.has_data()
    centre = float(np.mean(ax.get_xlim())) if drawn else float(rays[0].lon_deg[0])
    size = 1.5 * float(_style.setting("lines.markersize")) ** 2
    landed = np.array([r.landed for r in rays])
    lon = _near([r.lon_deg[-1] for r in rays], centre)
    lat = np.array([r.lat_deg[-1] for r in rays])
    ring: dict[str, Any] = {"edgecolors": "white", "linewidths": 0.6, "zorder": 4.0}
    if v is None:
        for mode, mark in _style.MODES.items():
            these = landed & np.array([r.mode is mode for r in rays])
            if these.any():
                filled = "X" if mark.marker == "x" else mark.marker  # with a white edge, to be seen on a map
                ax.scatter(
                    lon[these], lat[these], s=size, marker=filled, c=mark.color, label=f"{mark.label} ({these.sum()})", **ring
                )
    else:
        known = landed & np.isfinite(v)
        points = ax.scatter(
            lon[known], lat[known], s=1.2 * size, c=v[known], cmap=cmap or _style.ray_ramp(), **{**ring, "edgecolors": _style.INK}
        )
        if (unknown := landed & ~known).any():
            ax.scatter(lon[unknown], lat[unknown], s=1.2 * size, c=_style.NO_DATA, label=f"no value ({unknown.sum()})", **ring)
        if colorbar and known.any():
            _style.colorbar(ax, points, str(label))
    starts = np.unique([(float(_near(r.lon_deg[0], centre)), r.lat_deg[0]) for r in rays], axis=0)
    ax.scatter(starts[:, 0], starts[:, 1], s=2.5 * size, marker="*", c=_style.INK, label="transmitter", **ring)
    if not drawn:
        _finish(ax, "datalim")
    _style.legend_below(ax, title=f"{landed.sum()} of {len(rays)} rays landed")
    return ax


__all__ = ["latitude_text", "longitude_text", "plot_absorption_map", "plot_landings", "plot_map"]
