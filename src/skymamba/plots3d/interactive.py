# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The scene of `skymamba.plots3d.plot_globe` to turn and zoom in a browser or a notebook. It needs plotly (extra ``plots3d``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, RayPath
from ..optional import optional_import
from ..parameters import ParameterSet, default_parameters
from ..plots import _style
from ..plots.section import _sample
from ..tools import geo, land
from ..units import plasma_frequency_hz
from .globe import COAST, LAND, SEA, WALLS, GlobeView, _middle, along_the_ground, surface_height_km
from .power import power_grid, power_label, power_limits

if TYPE_CHECKING:
    from plotly.graph_objects import Figure

_HOVER = "%{customdata[0]:.0f} km along the path<br>%{customdata[1]:.0f} km high<br>"
_EYE = 1.25  # distance of the eye from the scene, in its own size
_SIZE = 2.6  # length of the longest side of the scene; more fills more of the page
_RAY_POINTS = 150


def _turned(view: GlobeView, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike) -> dict[str, Any]:
    """Coordinates in km with the path along x, its left side along y, and up along z; the origin is on the ground in its middle."""
    ahead, right, up = view._start()
    half = 0.5 * view.range_km / RE_KM
    middle, onward = np.cos(half) * up + np.sin(half) * ahead, np.cos(half) * ahead - np.sin(half) * up
    p = (RE_KM + view.height_scale * np.asarray(alt_km, dtype=float))[..., None] * geo.unit_vector(lat_deg, lon_deg)
    return {"x": _short(p @ onward), "y": _short(-(p @ right)), "z": _short(p @ middle - RE_KM)}


def _short(values: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Single precision, which is 1 m here and halves the size of the page."""
    return np.asarray(values, dtype=np.float32)


def _plotly_colors(cmap: Any) -> list[list[Any]]:
    at = np.linspace(0.0, 1.0, 33)
    return [[float(a), "rgb({:.0f},{:.0f},{:.0f})".format(*(255.0 * c for c in cmap(float(a))[:3]))] for a in at]


def _bar(title: str, x: float) -> dict[str, Any]:
    """Thin colour bar at the top; two of them stand side by side."""
    small = {"size": 11}
    place = {"orientation": "h", "x": x, "y": 1.0, "yanchor": "bottom", "len": 0.42, "thickness": 8, "nticks": 6}
    return {**place, "title": {"text": title, "side": "top", "font": small}, "tickfont": small}


def _joined(lines: Sequence[FloatArray]) -> FloatArray:
    """One array with a gap after each line, so that many lines are one object in the browser."""
    return np.concatenate([np.append(line, np.nan) for line in lines]) if lines else np.zeros(0)


def interactive_globe(
    view: GlobeView,
    medium: Medium | None = None,
    *,
    rays: RayPath | Sequence[RayPath] = (),
    surface_hz: float | None = None,
    wall: str = "path",
    lines: Sequence[tuple[str, npt.ArrayLike, npt.ArrayLike]] = (),
    power_on_wall: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike] | None = None,
    power_on_ground: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike] | None = None,
    zero: str = "",
    power_limits_db: tuple[float | None, float | None] = (None, None),
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> Figure:
    """Make a scene to turn in a browser: the ground, the plasma frequency on a wall, rays, and a surface of equal density.

    Pointing at a ray or at the wall gives the range, the height and the values there. A click in the legend hides a part. ``look_down_deg``
    and ``turn_deg`` of the view only give the first position of the eye.

    Parameters
    ----------
    view, medium, rays, wall, time_s
        As in `skymamba.plots3d.plot_globe`.
    surface_hz : float, optional
        Also draw the surface of `skymamba.plots3d.plot_surface` for this frequency.
    lines : sequence of (name, latitudes, longitudes)
        Lines on the ground, for example the field of view of a radar.
    power_on_wall : tuple of array_like, optional
        Range, height and power in decibels on the wall above the path, as in `skymamba.plots3d.plot_power_on_wall`.
        Pointing at it gives its value. Power below the weakest of the colours is left out. With a medium, use ``wall="back"``,
        or the ionosphere is drawn in the same place.
    power_on_ground : tuple of array_like, optional
        Range, distance to the right of the path and power in decibels on the ground, as in `skymamba.plots3d.plot_power_on_ground`.
    zero, power_limits_db
        What 0 dB is, and the weakest and strongest power of the colours: ``zero`` and ``limits`` of `skymamba.plots3d.plot_power_on_wall`.

    Returns
    -------
    plotly.graph_objects.Figure
        ``figure.write_html("scene.html")`` stores a page that works without a network; with ``include_plotlyjs="cdn"`` the page is small
        and loads plotly when it is opened.
    """
    go = optional_import("plotly.graph_objects", "plots3d")
    _style.choice("wall", wall, WALLS)
    params = params or default_parameters()
    figure = go.Figure()
    quiet: dict[str, Any] = {"hoverinfo": "skip", "showlegend": False}
    s, w = (axis[:: max(len(axis) // n, 1)] for axis, n in zip(view._ground(params), (300, 200), strict=True))
    lat, lon = view.places(s, w[:, None])
    flat = {"ambient": 1.0, "diffuse": 0.0, "specular": 0.0}
    ground = land.is_land(lat, lon).astype(np.uint8)
    colors: dict[str, Any] = {"colorscale": [[0.0, SEA], [1.0, LAND]], "cmin": 0.0, "cmax": 1.0, "showscale": False}
    figure.add_trace(go.Surface(**_turned(view, lat, lon, 0.0), surfacecolor=ground, lighting=flat, **colors, **quiet))
    coasts = [(a, np.where(view._on_ground(a, b), b, np.nan)) for a, b in land.coastlines() if view._on_ground(a, b).any()]
    shore = _turned(view, _joined([a for a, _ in coasts]), _joined([b for _, b in coasts]), 1.0)
    figure.add_trace(go.Scatter3d(**shore, mode="lines", line={"color": COAST, "width": 1.5}, **quiet))
    if medium is not None:
        _add_wall(figure, go, view, medium, time_s, wall, params)
    if surface_hz is not None and medium is not None:
        half = 0.25 * view.width_km
        across = np.linspace(-half, half, 41)
        along, height = surface_height_km(view, medium, surface_hz, across, time_s=time_s, params=params)
        at = _turned(view, *view.places(along, across[:, None]), height)
        figure.add_trace(
            go.Surface(
                **at,
                surfacecolor=_short(height),
                colorscale=_plotly_colors(_style.height_colors()),
                colorbar=_bar(f"Height of {surface_hz / 1e6:g} MHz (km)", 0.73),
                customdata=_short(np.stack([np.broadcast_to(along, height.shape), height], axis=-1)),
                hovertemplate=_HOVER + f"plasma frequency {surface_hz / 1e6:g} MHz<extra></extra>",
                opacity=0.7,
                name=f"plasma frequency {surface_hz / 1e6:g} MHz",
                showlegend=True,
            )
        )
    for name, a, b in lines:
        at = _turned(view, *along_the_ground(a, b), 2.0)
        figure.add_trace(go.Scatter3d(**at, mode="lines", line={"color": "#d4009b", "width": 5}, name=name, hoverinfo="name"))
    if power_on_wall is not None or power_on_ground is not None:
        _add_power(figure, go, view, (power_on_wall, power_on_ground), zero, power_limits(power_limits_db, params))
        _place_bars(figure)
    _add_rays(figure, go, view, [rays] if isinstance(rays, RayPath) else list(rays))
    turn, down = np.radians(view.turn_deg), np.radians(view.look_down_deg)
    eye = _EYE * np.array([np.cos(down) * np.sin(turn), -np.cos(down) * np.cos(turn), np.sin(down)])
    hidden = {axis: {"visible": False} for axis in ("xaxis", "yaxis", "zaxis")}
    # an orthographic scene is as large as its aspect ratio says, whatever the distance of the eye
    drawn = [t for t in figure.data if len(t.x)]  # there may be no coast in view
    size = [np.ptp([v for t in drawn for v in (np.nanmin(t[axis]), np.nanmax(t[axis]))]) for axis in "xyz"]
    ratio = {axis: float(_SIZE * length / max(size)) for axis, length in zip("xyz", size, strict=True)}
    camera = {
        "eye": dict(zip("xyz", eye.tolist(), strict=True)),
        "center": {"x": 0.0, "y": 0.0, "z": -0.05},
        "projection": {"type": "orthographic"},
    }
    note = f"azimuth {view.azimuth_deg:g}°, {view.range_km:g} km; heights ×{view.height_scale:g}"
    corner = {"x": 0.01, "y": 0.01, "xref": "paper", "yref": "paper", "xanchor": "left", "yanchor": "bottom"}
    figure.update_layout(
        scene={"aspectmode": "manual", "aspectratio": ratio, "camera": camera, **hidden},
        margin={"l": 0, "r": 0, "t": 50, "b": 36},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": 0.0, "yanchor": "top", "font": {"size": 11}},
        annotations=[{"text": note, "font": {"size": 11}, "showarrow": False, **corner}],
    )
    return figure


def _add_wall(figure: Any, go: Any, view: GlobeView, medium: Medium, time_s: float, wall: str, params: ParameterSet) -> None:
    s, h, ne = _sample(view.plane, medium, time_s, view.top_km / 300.0, params)
    s, h, ne = _middle(s)[::3], _middle(h)[::3], ne[::3, ::3]
    megahertz = np.asarray(plasma_frequency_hz(ne)) / 1e6
    right = -0.5 * view._side * view.width_km if wall == "back" else 0.0
    ranges, heights = np.meshgrid(s, h)
    figure.add_trace(
        go.Surface(
            **_turned(view, *view.places(ranges, right), heights),
            surfacecolor=_short(megahertz),
            cmin=0.0,
            colorscale=_plotly_colors(_style.density_colors()),
            colorbar=_bar("Plasma frequency (MHz)", 0.27),
            lighting={"ambient": 1.0, "diffuse": 0.0, "specular": 0.0},
            customdata=_short(np.stack([ranges, heights], axis=-1)),
            hovertemplate=_HOVER + "plasma frequency %{surfacecolor:.2f} MHz<extra></extra>",
            name="ionosphere above the path",
            showlegend=True,
        )
    )


def _add_power(
    figure: Any,
    go: Any,
    view: GlobeView,
    sheets: Sequence[tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike] | None],
    zero: str,
    limits: tuple[float, float],
) -> None:
    """Power on the wall and on the ground, with one colour bar for both."""
    bar = True
    for sheet, second in zip(sheets, ("alt_km", "right_km"), strict=True):
        if sheet is None:
            continue
        s, v, db = power_grid(("range_km", sheet[0]), (second, sheet[1]), sheet[2])
        ranges, other = np.meshgrid(s, v)
        on_wall = second == "alt_km"
        at = _turned(view, *view.places(ranges, 0.0 if on_wall else other), other if on_wall else 1.5)
        at["z"] = np.where(db >= limits[0], at["z"], np.nan)  # a gap
        where = "%{customdata[1]:.0f} km high" if on_wall else "%{customdata[1]:.0f} km to the right of it"
        figure.add_trace(
            go.Surface(
                **at,
                surfacecolor=_short(db),
                cmin=limits[0],
                cmax=limits[1],
                colorscale=_plotly_colors(_style.power_colors()),
                colorbar=_bar(power_label(zero), 0.5),
                showscale=bar,
                lighting={"ambient": 1.0, "diffuse": 0.0, "specular": 0.0},
                customdata=_short(np.stack([ranges, other], axis=-1)),
                hovertemplate="%{customdata[0]:.0f} km along the path<br>" + where + "<br>%{surfacecolor:.1f} dB<extra></extra>",
                name="power above the path" if on_wall else "power on the ground",
                showlegend=True,
            )
        )
        bar = False


def _place_bars(figure: Any) -> None:
    """Share the width of the page between the colour bars there are."""
    bars = [t for t in figure.data if t.type == "surface" and t.showscale is not False]
    for i, trace in enumerate(bars):
        trace.colorbar.update(x=(i + 0.5) / len(bars) if len(bars) > 1 else 0.5, len=min(0.42, 0.88 / len(bars)))


def _add_rays(figure: Any, go: Any, view: GlobeView, rays: Sequence[RayPath]) -> None:
    for status, mark in _style.STATUSES.items():
        these = [r for r in rays if r.status is status]
        if not these:
            continue
        some = [np.unique(np.linspace(0, r.alt_km.size - 1, _RAY_POINTS).round().astype(int)) for r in these]
        lat, lon, alt, group = (
            _joined([getattr(r, name)[i] for r, i in zip(these, some, strict=True)])
            for name in ("lat_deg", "lon_deg", "alt_km", "group_path_km")
        )
        alt = np.where(alt <= view.top_km, alt, np.nan)
        at = _turned(view, lat, lon, alt)
        along, right = view.plane.project(lat, lon)
        told = [along, alt, right, group]
        look = {"mode": "lines", "line": {"color": mark.color, "width": 4}, "name": f"{mark.label} ({len(these)})"}
        more = "%{customdata[2]:.1f} km to the right of it<br>group path %{customdata[3]:.0f} km<extra></extra>"
        figure.add_trace(go.Scatter3d(**at, **look, customdata=_short(np.stack(told, axis=-1)), hovertemplate=_HOVER + more))
    starts = sorted({(float(r.lat_deg[0]), float(r.lon_deg[0]), float(r.alt_km[0])) for r in rays})
    if starts:
        marker = {"mode": "markers", "marker": {"color": _style.INK, "size": 6, "symbol": "diamond"}}
        figure.add_trace(go.Scatter3d(**_turned(view, *np.array(starts).T), **marker, name="transmitter", hoverinfo="name"))


__all__ = ["interactive_globe"]
