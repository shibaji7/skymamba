# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays over the round Earth, in three dimensions: land and sea, a wall that shows the ionosphere, and surfaces of equal density.

`GlobeView` says which part of the Earth is drawn, and from where it is seen. `plot_globe` draws the ground, the medium and the rays, and
the other functions add to its axes. Everything is drawn on ordinary two-dimensional axes, in km: `GlobeView.xy` gives the position of a
place for anything else you want to add. `skymamba.plots3d.interactive_globe` makes the same scene to turn in a browser.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, RayPath, thin_layers
from ..errors import InputError
from ..optional import optional_import
from ..parameters import ParameterSet, default_parameters
from ..plots import _style
from ..plots.ground import latitude_text, longitude_text
from ..plots.section import (
    QUANTITIES,
    SectionPlane,
    _colored_lines,
    _projected,
    _ray_colors,
    _sample,
    _shades,
    _ticks,
    _values_along,
)
from ..tools import geo, land
from ..units import density_from_plasma_frequency_m3

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

LAND, SEA, COAST = "#c9c9c9", "#eaf1f6", "#6f6f6f"
WALLS = ("path", "back")
_MARGIN = 0.05  # ground before the start and after the end of the path, as a part of its length
_LINES_AROUND = 5.0  # room below the drawing for the label and the legend, in font sizes
_LINES_OF_BARS = 3.5  # and above it for the row of colour bars
_WIDE_IN = 5.0  # a figure at least this wide has four names in a row of the legend, others two
_EDGE_ON = 0.2  # cosine of the turn below which the wall would be seen from its edge
_GRID_DEG = (1.0, 2.0, 5.0, 10.0, 15.0, 30.0)


@dataclass(frozen=True)
class GlobeView:
    """A strip of the Earth along a great circle, the wall above it, and where they are seen from.

    The view is orthographic: parallel lines stay parallel, and nothing gets smaller with distance.
    """

    lat_deg: float
    lon_deg: float
    azimuth_deg: float
    """Direction of the path at its start, clockwise from north."""
    range_km: float
    """Length of the path along the ground."""
    top_km: float
    """Height of the wall."""
    width_km: float = 1500.0
    """Width of the ground, half of it on each side of the path."""
    height_scale: float = 2.0
    """Heights are drawn this many times larger; 1 for true proportions. The figure says so."""
    look_down_deg: float = 25.0
    """Angle at which the middle of the ground is seen: 90 is from straight above."""
    turn_deg: float = -20.0
    """0 looks across the path from its right side, positive from farther ahead, 180 from its left side."""

    def __post_init__(self) -> None:
        self.plane  # noqa: B018 (checks the place and the lengths)
        if not np.isfinite([self.width_km, self.height_scale, self.look_down_deg, self.turn_deg]).all():
            raise InputError(f"a GlobeView needs finite numbers, got {self}")
        if not 0.0 < self.width_km <= np.pi * RE_KM or self.height_scale <= 0.0 or not 0.0 < self.look_down_deg <= 90.0:  # noqa: PLR2004
            raise InputError(f"width_km and height_scale must be above 0, and look_down_deg above 0 and at most 90: {self}")
        if abs(np.cos(np.radians(self.turn_deg))) < _EDGE_ON:
            raise InputError(f"turn_deg = {self.turn_deg:g} looks along the path, where the wall is seen from its edge")

    @property
    def plane(self) -> SectionPlane:
        """The same path for `skymamba.plots.plot_section`."""
        return SectionPlane(self.lat_deg, self.lon_deg, self.azimuth_deg, self.range_km, self.top_km)

    @property
    def _side(self) -> float:
        """1 if seen from the right of the path, -1 from its left."""
        return float(np.sign(np.cos(np.radians(self.turn_deg))))

    def places(self, range_km: npt.ArrayLike, right_km: npt.ArrayLike = 0.0) -> tuple[FloatArray, FloatArray]:
        """Latitude and longitude of a point at a range along the path and a distance to its right."""
        s, w = np.broadcast_arrays(np.asarray(range_km, dtype=float), np.asarray(right_km, dtype=float))
        ahead, right, up = self._start()
        along = np.cos(s / RE_KM)[..., None] * up + np.sin(s / RE_KM)[..., None] * ahead
        v = np.cos(w / RE_KM)[..., None] * along + np.sin(w / RE_KM)[..., None] * right
        lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
        return np.asarray(lat), geo.wrap_longitude_deg(np.degrees(np.arctan2(v[..., 1], v[..., 0])))

    def _start(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Unit vectors ahead, right and up at the start of the path."""
        east, north = geo.east_north(self.lat_deg, self.lon_deg)
        azimuth = np.radians(self.azimuth_deg)
        ahead = np.sin(azimuth) * east + np.cos(azimuth) * north
        right = np.cos(azimuth) * east - np.sin(azimuth) * north
        return ahead, right, geo.unit_vector(self.lat_deg, self.lon_deg)

    def _screen(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Unit vectors to the right and up in the drawing and towards the eye, and the point at the origin of the drawing."""
        ahead, right, up = self._start()
        half = 0.5 * self.range_km / RE_KM
        middle, onward = np.cos(half) * up + np.sin(half) * ahead, np.cos(half) * ahead - np.sin(half) * up
        turn, down = np.radians(self.turn_deg), np.radians(self.look_down_deg)
        level = np.cos(turn) * right + np.sin(turn) * onward
        eye = np.sin(down) * middle + np.cos(down) * level
        across = np.cross(middle, level)
        return across, np.cross(eye, across), eye, RE_KM * middle

    def xy(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike = 0.0) -> tuple[FloatArray, FloatArray]:
        """Position in the drawing, in km from the middle of the path; NaN behind the Earth."""
        across, upwards, eye, origin = self._screen()
        radius = RE_KM + self.height_scale * np.asarray(alt_km, dtype=float)
        p = radius[..., None] * geo.unit_vector(lat_deg, lon_deg)
        towards = p @ eye
        hidden = (towards < 0.0) & (np.sum(p * p, axis=-1) - towards**2 < RE_KM**2)
        return tuple(np.where(hidden, np.nan, (p - origin) @ axis) for axis in (across, upwards))  # type: ignore[return-value]

    def on_ground(self, x_km: npt.ArrayLike, y_km: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """The place on the ground that a position in the drawing shows: range along the path and distance to its right, in km.

        NaN beside the Earth.
        """
        across, upwards, eye, origin = self._screen()
        x, y = np.broadcast_arrays(np.asarray(x_km, dtype=float), np.asarray(y_km, dtype=float))
        p = origin + x[..., None] * across + y[..., None] * upwards
        level = p - (p @ eye)[..., None] * eye
        with np.errstate(invalid="ignore"):
            v = (level + np.sqrt(RE_KM**2 - np.sum(level**2, axis=-1))[..., None] * eye) / RE_KM
        ahead, right, up = self._start()
        return np.asarray(RE_KM * np.arctan2(v @ ahead, v @ up)), np.asarray(RE_KM * np.arcsin(np.clip(v @ right, -1.0, 1.0)))

    def on_wall(self, x_km: npt.ArrayLike, y_km: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """The place on the wall above the path that a position in the drawing shows: range along the path and height, in km.

        NaN where the Earth hides it.
        """
        across, upwards, eye, origin = self._screen()
        ahead, right, up = self._start()
        if abs(eye @ right) < _EDGE_ON:
            raise InputError(f"look_down_deg = {self.look_down_deg:g} sees the wall from its edge")
        x, y = np.broadcast_arrays(np.asarray(x_km, dtype=float), np.asarray(y_km, dtype=float))
        p = origin + x[..., None] * across + y[..., None] * upwards
        p = p - ((p @ right) / (eye @ right))[..., None] * eye
        s, h = RE_KM * np.arctan2(p @ ahead, p @ up), (np.linalg.norm(p, axis=-1) - RE_KM) / self.height_scale
        hidden = np.isnan(self.xy(*self.places(s), np.maximum(h, 0.0))[0])
        return np.where(hidden, np.nan, s), np.where(hidden, np.nan, h)

    def _on_ground(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """Whether places are on the strip that is drawn."""
        s, right = self.plane.project(lat_deg, lon_deg)
        margin = _MARGIN * self.range_km
        return (s >= -margin) & (s <= self.range_km + margin) & (np.abs(right) <= 0.5 * self.width_km)

    def _ground(self, params: ParameterSet) -> tuple[FloatArray, FloatArray]:
        """Edges of the cells of the ground: along the path, and across it from the far side to the near one."""
        margin, n = _MARGIN * self.range_km, int(params.number("globe_plot.ground_cells"))
        s = np.linspace(-margin, self.range_km + margin, n + 1)
        half = 0.5 * self._side * self.width_km
        return s, np.linspace(-half, half, max(int(np.ceil(self.width_km / (s[1] - s[0]))), 2) + 1)

    def _outline(self, wall_km: float = 0.0) -> FloatArray:
        """Points on the edge of everything that is drawn, with the wall at a distance to the right of the path."""
        margin, half = _MARGIN * self.range_km, 0.5 * self.width_km
        s = np.linspace(-margin, self.range_km + margin, 100)
        path = np.linspace(0.0, self.range_km, 100)
        parts = [self.xy(*self.places(s, w)) for w in (-half, half)]
        parts += [self.xy(*self.places(e, np.linspace(-half, half, 100))) for e in (s[0], s[-1])]
        parts.append(self.xy(*self.places(path, wall_km), self.top_km))
        points = np.concatenate([np.stack(p, axis=-1) for p in parts])
        return points[np.isfinite(points).all(axis=-1)]


def _axes(view: GlobeView, ax: Axes | None, bars: int, wall_km: float) -> Axes:
    if ax is not None:
        return _style.axes(ax)
    wide, high = np.ptp(view._outline(wall_km), axis=0)
    width = float(_style.setting("figure.figsize")[0])
    around = _style.points(_LINES_AROUND + _LINES_OF_BARS * (bars > 0)) / 72.0
    return _style.axes(None, layout="compressed", figsize=(width, min(width * high / wide, 1.2 * width) + around))


def _legend(ax: Axes) -> None:
    wide = float(ax.get_figure(root=True).get_figwidth()) >= _WIDE_IN  # type: ignore[union-attr]
    _style.legend_below(ax, below=2.6, columns=4 if wide else 2)


def _mesh(ax: Axes, x: FloatArray, y: FloatArray, colors: npt.NDArray[Any], **look: Any) -> Any:
    """Coloured cells between corners; a cell with a corner behind the Earth is left out."""
    seen = np.isfinite(x) & np.isfinite(y)
    whole = seen[1:, 1:] & seen[1:, :-1] & seen[:-1, 1:] & seen[:-1, :-1]
    mask = ~whole if colors.ndim == 2 else np.repeat(~whole[..., None], colors.shape[-1], axis=-1)  # noqa: PLR2004
    shown = np.ma.masked_invalid(np.ma.array(colors, mask=mask))
    return ax.pcolormesh(np.where(seen, x, 0.0), np.where(seen, y, 0.0), shown, shading="flat", rasterized=True, **look)


def _middle(edges: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (edges[1:] + edges[:-1]))


def _ground_colors(lat: FloatArray, lon: FloatArray) -> FloatArray:
    rgb = optional_import("matplotlib.colors", "plots").to_rgb
    return np.asarray(np.where(land.is_land(lat, lon)[..., None], rgb(LAND), rgb(SEA)))


def _draw_ground(view: GlobeView, ax: Axes, params: ParameterSet) -> None:
    s, w = view._ground(params)
    x, y = view.xy(*view.places(s, w[:, None]))
    _mesh(ax, x, y, _ground_colors(*view.places(_middle(s), _middle(w)[:, None])), zorder=1.0)
    for lat, lon in land.coastlines():
        inside = view._on_ground(lat, lon)
        if inside.any():
            _line(view, ax, np.where(inside, lat, np.nan), lon, 0.0, color=COAST, linewidth=0.5, zorder=1.3)
    _draw_grid(view, ax, s, w)


def _line(view: GlobeView, ax: Axes, lat: npt.ArrayLike, lon: npt.ArrayLike, alt: npt.ArrayLike, **look: Any) -> None:
    ax.plot(*view.xy(lat, lon, alt), **look)


def _step(span: float) -> float:
    """Distance between lines of the grid of the Earth, for about four of them."""
    return next((step for step in _GRID_DEG if span / step <= 5.0), _GRID_DEG[-1])  # noqa: PLR2004


def _draw_grid(view: GlobeView, ax: Axes, s: FloatArray, w: FloatArray) -> None:
    """Meridians and parallels, named where they meet the near edge of the ground."""
    lat, lon = view.places(s, w[:, None])
    centre = float(view.places(0.5 * view.range_km)[1])
    lon = centre + geo.wrap_longitude_deg(lon - centre)
    x, y = view.xy(lat, lon)
    look: dict[str, Any] = {"colors": "#8a97a3", "linewidths": 0.4, "linestyles": "solid", "alpha": 0.7, "zorder": 1.2}
    named: list[float] = []
    apart = 0.09 * float(np.nanmax(x) - np.nanmin(x))  # room for one name
    poles = float(np.abs(lat).max()) > 80.0  # noqa: PLR2004 (meridians crowd there)
    for values, name in ((lat, latitude_text), (lon, longitude_text)):
        step = 30.0 if poles and values is lon else _step(float(np.ptp(values)))
        levels = np.arange(np.ceil(np.min(values) / step), np.floor(np.max(values) / step) + 1.0) * step
        shown = np.ma.array(values, mask=~np.isfinite(x))
        if poles and values is lon:
            shown = np.ma.masked_where(np.abs(lat) > 85.0, shown)  # noqa: PLR2004
        if not levels.size:
            continue
        ax.contour(np.nan_to_num(x), np.nan_to_num(y), shown, levels=levels, **look)
        edge = values[-1]
        for level in levels:
            for i in np.flatnonzero((edge[1:] > level) != (edge[:-1] > level)):
                clear = all(abs(float(x[-1, i]) - other) > apart for other in named)
                if abs(edge[i + 1] - edge[i]) < step and np.isfinite(x[-1, i]) and clear:
                    named.append(float(x[-1, i]))
                    ax.annotate(
                        name(float(geo.wrap_longitude_deg(level)) if values is lon else float(level)),
                        (float(x[-1, i]), float(y[-1, i])),
                        (0.0, -_style.points(0.4)),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        color=_style.SOFT_INK,
                        fontsize=0.85 * _style.points(1.0),
                        annotation_clip=False,
                    )


def _draw_frame(view: GlobeView, ax: Axes, wall_km: float) -> None:
    """The edge of the wall with its heights, and the path with its ranges."""
    path = np.linspace(0.0, view.range_km, 200)
    line: dict[str, Any] = {"color": _style.SOFT_INK, "linewidth": 0.7}
    for h in (0.0, view.top_km):
        _line(view, ax, *view.places(path, wall_km), h, **line, zorder=2.2)
    for s in (0.0, view.range_km):
        _line(view, ax, *view.places([s, s], wall_km), [0.0, view.top_km], **line, zorder=2.2)
    if wall_km:
        _line(view, ax, *view.places(path), 0.0, color=_style.INK, linewidth=0.9, zorder=1.5)
    text: dict[str, Any] = {
        "textcoords": "offset points",
        "annotation_clip": False,
        "fontsize": _style.setting("xtick.labelsize"),
    }
    gap = _style.points(0.6)
    for h in _ticks(view.top_km, 5):
        if h > 0.0:
            x, y = view.xy(*view.places(0.0, wall_km), h)
            if np.isfinite(x):
                ha = "right" if view._side > 0.0 else "left"
                ax.annotate(f"{h:g} km", (float(x), float(y)), (-view._side * gap, 0.0), ha=ha, va="center", **text)
    halo = [optional_import("matplotlib.patheffects", "plots").withStroke(linewidth=2.0, foreground="white")]
    for s in _ticks(view.range_km, 6):
        x, y = view.xy(*view.places(s))
        if s > 0.0 and np.isfinite(x):
            ax.plot(float(x), float(y), marker="|", color=_style.INK, markersize=4.0, zorder=3.2)
            place: dict[str, Any] = {"ha": "center", "va": "top", "zorder": 3.6, "path_effects": halo}
            ax.annotate(f"{s:g}", (float(x), float(y)), (0.0, -gap), **place, **text)
    everything = view._outline(wall_km)
    (left, low), (right, high) = everything.min(axis=0), everything.max(axis=0)
    ax.set(xlim=(left, right), ylim=(low, high), xticks=[], yticks=[], facecolor="none", aspect="equal")
    ax.spines[:].set_visible(False)
    taller = f"; heights ×{view.height_scale:g}" if view.height_scale != 1.0 else ""
    ax.set_xlabel(f"Ground range (km), azimuth {view.azimuth_deg:g}°{taller}", labelpad=0.6 * _style.points(1.0))


def plot_globe(  # noqa: PLR0913 (all but two are settings with a default)
    view: GlobeView,
    medium: Medium | None = None,
    *,
    rays: RayPath | Sequence[RayPath] = (),
    color_by: str | Sequence[npt.ArrayLike] | None = None,
    color_label: str | None = None,
    wall: str = "path",
    quantity: str = "plasma_frequency",
    time_s: float = 0.0,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw a strip of the Earth, the ionosphere on a wall above it, and rays.

    Parameters
    ----------
    view : GlobeView
        Which part of the Earth, and from where it is seen.
    medium : Medium, optional
        Shown on the wall, as it is above the path. None draws the ground and the edge of the wall only.
    rays : RayPath or sequence of RayPath
        Drawn by `plot_rays`; call that function for more settings.
    color_by, color_label : optional
        Colour along the rays, as in `skymamba.plots.plot_rays`.
    wall : str
        ``"path"`` puts the wall above the path. ``"back"`` moves it to the far edge of the ground, so that rays that leave the path to
        both sides stay in front of it; it still shows the medium above the path.
    quantity : str
        ``"plasma_frequency"`` in MHz with even colours from 0, or ``"density"`` in m^-3 with logarithmic colours.
    limits : (float or None, float or None)
        Ends of the colours, in the unit of the colour bar.
    ax : matplotlib.axes.Axes, optional
        Ordinary axes. None makes a new figure of the right shape.
    """
    _style.choice("quantity", quantity, QUANTITIES)
    _style.choice("wall", wall, WALLS)
    params = params or default_parameters()
    wall_km = -0.5 * view._side * view.width_km if wall == "back" else 0.0
    ax = _axes(view, ax, colorbar * ((medium is not None) + (color_by is not None)), wall_km)
    _draw_ground(view, ax, params)
    _draw_frame(view, ax, wall_km)
    if medium is not None:
        s, h, ne = _sample(view.plane, medium, time_s, view.top_km / 300.0, params)
        shades = _shades(ne, quantity, limits, params)
        x, y = view.xy(*view.places(s, wall_km), h[:, None])
        mesh = _mesh(ax, x, y, shades.values, norm=shades.norm, cmap=cmap or _style.density_colors(), zorder=2.0)
        if not np.isfinite(ne).all():
            ax.scatter([], [], marker="s", color=_style.NO_DATA, label="outside the medium")
        if colorbar:
            _style.colorbar_in_a_row(ax, mesh, shades.label, extend=shades.extend)
    if isinstance(rays, RayPath) or len(rays):
        plot_rays(view, rays, color_by=color_by, color_label=color_label, colorbar=colorbar, ax=ax, params=params)
    else:
        _legend(ax)
    return ax


def plot_rays(
    view: GlobeView,
    rays: RayPath | Sequence[RayPath],
    *,
    color_by: str | Sequence[npt.ArrayLike] | None = None,
    color_label: str | None = None,
    color: str | None = None,
    label: str | None = None,
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    legend: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw rays where they are in space, over the axes of `plot_globe`.

    How a ray ended shows in its colour, line and end marker, as in `skymamba.plots.plot_rays`. A ray is paler where it is behind the wall.

    Parameters
    ----------
    color_by, color_label : optional
        Colour along the rays, as in `skymamba.plots.plot_rays`.
    color, label : str, optional
        One colour and one name for all of these rays instead, to tell them from others.
    """
    params = params or default_parameters()
    rays = [rays] if isinstance(rays, RayPath) else list(rays)
    if color is not None and color_by is not None:
        raise InputError("give either color or color_by")
    drawn = [_projected(view.plane, r) for r in rays]
    within = [np.where(d.alt_km <= view.top_km, d.alt_km, np.nan) for d in drawn]
    lines = [view.xy(r.lat_deg, r.lon_deg, h) for r, h in zip(rays, within, strict=True)]
    width = _style.setting("lines.linewidth")
    if color_by is not None and rays:
        values, name = _values_along(rays, drawn, color_by, color_label)
        shades = _colored_lines(ax, lines, values, None, _ray_colors(values, color_by == "sideways", cmap))
        if colorbar:
            _style.colorbar_in_a_row(ax, shades, name)
    else:
        halo = _style.INK if color in ("white", "w") else "white"
        limit = -params.number("globe_plot.behind_part") * view.width_km
        for ray, d, (x, y) in zip(rays, drawn, lines, strict=True):
            mark = _style.STATUSES[ray.status]
            look = {"color": color or mark.color, "linestyle": "-" if color else mark.line, "linewidth": width}
            front = view._side * d.right_km >= limit
            ax.plot(np.where(front, x, np.nan), y, color=halo, linewidth=width + 1.0, alpha=0.8, zorder=3.0)
            ax.plot(np.where(front, x, np.nan), y, **look, zorder=3.1)
            if not front.all():
                ax.plot(np.where(front, np.nan, x), y, **look, alpha=0.4, zorder=2.6)
    _draw_ends(view, ax, rays, lines, color, label, plain=color_by is not None)
    if legend:
        _legend(ax)
    return ax


def _draw_ends(
    view: GlobeView,
    ax: Axes,
    rays: Sequence[RayPath],
    lines: Sequence[tuple[FloatArray, FloatArray]],
    color: str | None,
    label: str | None,
    *,
    plain: bool,
) -> None:
    """Where the rays start and end, with their number in the legend."""
    size = float(_style.setting("lines.markersize"))
    for status, mark in _style.STATUSES.items():
        these = [i for i, r in enumerate(rays) if r.status is status]
        if not these:
            continue
        shade = color or (_style.INK if plain else mark.color)
        name = f"{label}: {mark.label} ({len(these)})" if label else f"{mark.label} ({len(these)})"
        look: dict[str, Any] = {"marker": mark.marker, "markersize": size, "markerfacecolor": shade, "markeredgecolor": "white"}
        ax.plot([], [], color=shade, linestyle="none" if plain else "-" if color else mark.line, label=name, **look)
        ends = np.array([(lines[i][0][-1], lines[i][1][-1]) for i in these])
        ax.plot(*ends.T, linestyle="none", markeredgewidth=0.6, zorder=4.0, **look)
    starts = {(float(r.lat_deg[0]), float(r.lon_deg[0]), float(r.alt_km[0])) for r in rays}
    for start in starts:
        ax.plot(
            *(float(v) for v in view.xy(*start)),
            marker="^",
            color=_style.INK,
            markeredgecolor="white",
            markersize=1.6 * size,
            zorder=4.1,
        )


def along_the_ground(lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """The same line with more points: places more than 50 km apart are joined by a great circle and not by a tunnel."""
    lat, lon = (np.atleast_1d(a) for a in np.broadcast_arrays(np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float)))
    parts = [(lat[:1], lon[:1])]
    for i, gap in enumerate(geo.distance_km(lat[:-1], lon[:-1], lat[1:], lon[1:])):
        n = int(gap // 50.0) + 2 if np.isfinite(gap) else 2
        if n > 2:  # noqa: PLR2004
            a, b, _ = geo.path_points(lat[i], lon[i], lat[i + 1], lon[i + 1], n)
            parts.append((a[1:-1], b[1:-1]))
        parts.append((lat[i + 1 : i + 2], lon[i + 1 : i + 2]))
    return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])


def plot_line(
    view: GlobeView,
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    alt_km: npt.ArrayLike | None = None,
    *,
    ax: Axes,
    legend: bool = True,
    **line: Any,
) -> Axes:
    """Draw a line or markers through places: the field of view of a radar, the path of an eclipse, a coast of your own, stations.

    Without ``alt_km`` it is on the ground: the places are joined by great circles, and only the part on the ground that is drawn is shown.
    ``line`` goes to ``ax.plot``, for example ``color``, ``label``, ``marker`` and ``linestyle``.
    """
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float))
    if alt_km is None:
        if not line.get("marker"):
            lat, lon = along_the_ground(lat, lon)
        lat = np.where(view._on_ground(lat, lon), lat, np.nan)
    settings = {
        "color": "#d4009b",
        "linewidth": 1.4 * _style.setting("lines.linewidth"),
        "zorder": 1.6 if alt_km is None else 3.3,
    }
    _line(view, ax, lat, lon, 0.0 if alt_km is None else alt_km, **{**settings, **line})
    if legend and "label" in line:
        _legend(ax)
    return ax


def plot_map(
    view: GlobeView,
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    values: npt.ArrayLike,
    *,
    label: str,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    opacity: float = 0.75,
    colorbar: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Colour the ground by values on a grid of places, such as absorption or the part of the Sun that an eclipse covers.

    Parameters
    ----------
    lat_deg, lon_deg : array_like
        Axes of the grid, increasing. The values are taken as linear between its points.
    values : array_like
        Shape (latitudes, longitudes). The ground keeps its colour where the value is NaN and outside the grid.
    label : str
        What the values are, with their unit.
    limits : (float or None, float or None)
        Ends of the colours.
    opacity : float
        1 hides land and sea.
    """
    lat = _style.one_dimensional("lat_deg", lat_deg, least=2)
    lon = _style.one_dimensional("lon_deg", np.unwrap(np.asarray(lon_deg, dtype=float), period=360.0), least=2)
    v = np.asarray(values, dtype=float)
    if v.shape != (lat.size, lon.size):
        raise InputError(f"values has shape {v.shape}, expected (latitudes, longitudes) = {(lat.size, lon.size)}")
    from scipy.interpolate import RegularGridInterpolator

    params = params or default_parameters()
    s, w = view._ground(params)
    at_lat, at_lon = view.places(_middle(s), _middle(w)[:, None])
    centre = 0.5 * (lon[0] + lon[-1])
    at_lon = centre + geo.wrap_longitude_deg(at_lon - centre)
    shown = RegularGridInterpolator((lat, lon), v, bounds_error=False)((at_lat, at_lon))
    x, y = view.xy(*view.places(s, w[:, None]))
    scale = _scale(shown, limits, cmap or _style.sequential())
    # mixed here and drawn opaque: cells that are drawn half transparent show their edges
    part = opacity * np.isfinite(shown)[..., None]
    mixed = part * scale.to_rgba(np.nan_to_num(shown))[..., :3] + (1.0 - part) * _ground_colors(at_lat, at_lon)
    _mesh(ax, x, y, mixed, zorder=1.1)
    if colorbar:
        _style.colorbar_in_a_row(ax, scale, label)
    return ax


def _scale(values: FloatArray, limits: tuple[float | None, float | None], cmap: str | Colormap) -> Any:
    """Colours over the finite values, or between the limits given."""
    known: FloatArray = values[np.isfinite(values)]
    low, high = (float(np.min(known)), float(np.max(known))) if known.size else (0.0, 1.0)
    norm = optional_import("matplotlib.colors", "plots").Normalize(
        low if limits[0] is None else limits[0], high if limits[1] is None else limits[1]
    )
    return optional_import("matplotlib.cm", "plots").ScalarMappable(norm, cmap)


def surface_height_km(
    view: GlobeView,
    medium: Medium,
    freq_hz: float,
    right_km: npt.ArrayLike,
    *,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Ranges along the path, and the lowest height where the plasma frequency reaches ``freq_hz``, shape (right_km, ranges).

    NaN where it does not reach it below the top of the view.
    """
    if not (np.isfinite(freq_hz) and freq_hz > 0.0):
        raise InputError(f"freq_hz must be above 0, got {freq_hz}")
    params = params or default_parameters()
    s = np.linspace(0.0, view.range_km, int(params.number("globe_plot.surface_cells")) + 1)
    h = np.linspace(0.0, view.top_km, int(np.ceil(view.top_km / params.number("globe_plot.surface_step_km"))) + 1)
    for layer in thin_layers(medium):
        bottom, top = max(layer.bottom_km, 0.0), min(layer.top_km, view.top_km)
        if top > bottom and np.isfinite(layer.scale_km):
            h = np.union1d(h, np.linspace(bottom, top, int(np.ceil(2.0 * (top - bottom) / layer.scale_km)) + 1))
    lat, lon = view.places(s, np.asarray(right_km, dtype=float)[:, None])
    found, before = np.full(lat.shape, np.nan), np.zeros(lat.shape)
    level = float(density_from_plasma_frequency_m3(freq_hz))
    for low, high in pairwise(h):
        ne = np.nan_to_num(medium.state(lat, lon, high, time_s).ne_m3, nan=0.0)
        now = np.isnan(found) & (ne >= level)
        found[now] = low + (high - low) * (level - before[now]) / (ne[now] - before[now])
        before = ne
        if np.isfinite(found).all():
            break
    return s, found


def plot_surface(
    view: GlobeView,
    medium: Medium,
    freq_hz: float,
    *,
    width_km: float | None = None,
    time_s: float = 0.0,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw the surface where the plasma frequency first reaches ``freq_hz``: the mirror for waves of that frequency from straight below.

    It shows the shape of waves, tilts and bubbles. The colour is its height, and light from the side shows its slopes. A wave at an angle
    turns lower: at f cos(i) for the frequency f and the angle of incidence i, over a flat Earth.

    Parameters
    ----------
    width_km : float, optional
        Width across the path; None takes half of the ground.
    limits : (float or None, float or None)
        Ends of the colours, in km.
    """
    params = params or default_parameters()
    width = 0.5 * view.width_km if width_km is None else width_km
    s_step = view.range_km / params.number("globe_plot.surface_cells")
    half = 0.5 * view._side * width
    w = np.linspace(
        -half, half, max(int(np.ceil(width / s_step)), 4) + 1
    )  # from the far side to the near one, so that near hides far
    s, height = surface_height_km(view, medium, freq_hz, w, time_s=time_s, params=params)
    if not np.isfinite(height).any():
        raise InputError(f"the plasma frequency does not reach {freq_hz / 1e6:g} MHz below {view.top_km:g} km in this view")
    x, y = view.xy(*view.places(s, w[:, None]), height)
    x = np.where(np.isfinite(height), x, np.nan)
    middle = 0.25 * (height[1:, 1:] + height[1:, :-1] + height[:-1, 1:] + height[:-1, :-1])
    scale = _scale(height, limits, cmap or _style.height_colors())
    slope = view.height_scale * np.diff(0.5 * (height[1:] + height[:-1]), axis=1) / np.diff(s)
    light = np.clip(0.86 + 0.5 * np.nan_to_num(slope) / np.sqrt(1.0 + np.nan_to_num(slope) ** 2), 0.55, 1.15)[..., None]
    rgb = np.clip(scale.to_rgba(np.nan_to_num(middle))[..., :3] * light, 0.0, 1.0)
    split = int(np.searchsorted(view._side * w, 0.0))
    for part, order in ((slice(0, split + 1), 1.9), (slice(split, None), 2.5)):  # behind and in front of the wall
        if x[part].shape[0] > 1:
            cells = slice(part.start, None if part.stop is None else split)
            _mesh(ax, x[part], y[part], rgb[cells], zorder=order)
    if colorbar:
        _style.colorbar_in_a_row(ax, scale, f"Height of {freq_hz / 1e6:g} MHz (km)")
    return ax


__all__ = [
    "GlobeView",
    "along_the_ground",
    "plot_globe",
    "plot_line",
    "plot_map",
    "plot_rays",
    "plot_surface",
    "surface_height_km",
]
