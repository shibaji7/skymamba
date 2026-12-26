# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""A vertical plane through the ionosphere, with rays.

`SectionPlane` says where the plane is and how it is drawn. In the curved drawing the Earth and the layers are curved, distances are true
in every direction, and a ray in free space is a straight line. In the flat drawing range and height are the two axes, and such a ray
bends upwards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.ndimage import maximum_filter1d

from ..constants import RE_KM
from ..contracts import FloatArray, Medium, RayPath, thin_layers
from ..errors import InputError
from ..optional import optional_import
from ..parameters import ParameterSet, default_parameters
from ..tools import geo
from ..units import plasma_frequency_hz
from . import _style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

QUANTITIES = ("plasma_frequency", "density")
ALONG_RAY = {
    "group_path": "Group path (km)",
    "phase_path": "Phase path (km)",
    "ray_length": "Length along the ray (km)",
    "sideways": "Distance from the plane, right positive (km)",
}
_ROUNDING_KM = 1.0e-3  # a landed ray may end this far below the ground
_LINES_AROUND = 10.0  # room below a curved section for its scale and the legend, in font sizes
_LINES_PER_BAR = 6.0  # and for each colour bar
_GROUND_PART = 0.05  # thickness of the drawn ground, as a part of the height of the drawing


@dataclass(frozen=True)
class SectionPlane:
    """The vertical plane along a great circle, from the ground up to ``top_km``."""

    lat_deg: float
    lon_deg: float
    azimuth_deg: float
    """Direction of the plane at its start, clockwise from north."""
    range_km: float
    """Length along the ground."""
    top_km: float
    curved: bool = True
    """Draw the Earth curved. False: range and height as straight axes."""
    vertical_stretch: float = 1.0
    """Curved drawing only: makes everything this much taller, for long and low sections. Straight lines stay straight, angles do not."""

    def __post_init__(self) -> None:
        numbers = (self.lat_deg, self.lon_deg, self.azimuth_deg, self.range_km, self.top_km, self.vertical_stretch)
        if not np.isfinite(numbers).all() or abs(self.lat_deg) > 90.0:  # noqa: PLR2004
            raise InputError(f"a SectionPlane needs finite numbers and a latitude within 90 degrees, got {self}")
        if not 0.0 < self.range_km <= np.pi * RE_KM or self.top_km <= 0.0 or self.vertical_stretch <= 0.0:
            raise InputError(
                f"range_km must be above 0 and at most half way around the Earth, top_km and vertical_stretch above 0: {self}"
            )

    def places(self, range_km: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Latitude and longitude at a distance along the ground from the start."""
        return geo.destination(self.lat_deg, self.lon_deg, self.azimuth_deg, range_km)

    def project(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Ground range of the nearest point of the plane, and distance from the plane (positive to the right), both in km.

        The range is negative behind the start.
        """
        east, north = geo.east_north(self.lat_deg, self.lon_deg)
        up, azimuth = geo.unit_vector(self.lat_deg, self.lon_deg), np.radians(self.azimuth_deg)
        ahead = np.sin(azimuth) * east + np.cos(azimuth) * north
        right = np.cos(azimuth) * east - np.sin(azimuth) * north
        v = geo.unit_vector(lat_deg, lon_deg)
        return RE_KM * np.arctan2(v @ ahead, v @ up), RE_KM * np.arcsin(np.clip(v @ right, -1.0, 1.0))

    def xy(self, range_km: npt.ArrayLike, alt_km: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Position in the drawing, in km. Curved: the origin is on the ground in the middle of the section, y upwards."""
        s, h = np.broadcast_arrays(np.asarray(range_km, dtype=float), np.asarray(alt_km, dtype=float))
        if not self.curved:
            return s, h
        angle = self._angle(s)
        # y = (R + h) cos(angle) - R, without the loss of digits
        return (RE_KM + h) * np.sin(angle), h * np.cos(angle) - 2.0 * RE_KM * np.sin(0.5 * angle) ** 2

    def _angle(self, range_km: npt.ArrayLike) -> FloatArray:
        return np.asarray((np.asarray(range_km, dtype=float) - 0.5 * self.range_km) / RE_KM)

    def _outline(self, bottom_km: float, top_km: float) -> FloatArray:
        s = np.linspace(0.0, self.range_km, 200)
        x, y = self.xy(np.concatenate([s, s[::-1]]), np.repeat([bottom_km, top_km], s.size))
        return np.stack([x, y], axis=-1)


def _ticks(largest: float, count: int) -> FloatArray:
    ticks = optional_import("matplotlib.ticker", "plots").MaxNLocator(count, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, largest)
    return np.asarray(ticks[(ticks >= 0.0) & (ticks <= largest * (1.0 + 1e-9))])


def _pair(plane: SectionPlane, range_km: float, alt_km: float) -> tuple[float, float]:
    x, y = plane.xy(range_km, alt_km)
    return float(x), float(y)


def _axes(plane: SectionPlane, ax: Axes | None, bars: int) -> Axes:
    """New axes in a figure just high enough: a curved section has a height of its own."""
    if ax is not None or not plane.curved:
        return _style.axes(ax)
    wide, high = np.ptp(plane._outline(0.0, plane.top_km), axis=0) * (1.0, plane.vertical_stretch)
    width = float(_style.pyplot().rcParams["figure.figsize"][0])
    around = _style.points(_LINES_AROUND + _LINES_PER_BAR * bars) / 72.0
    return _style.axes(None, layout="compressed", figsize=(width, min(0.85 * width * high / wide, 1.2 * width) + around))


def _draw_frame(plane: SectionPlane, ax: Axes) -> None:
    ax.set_xlabel(f"Ground range (km), azimuth {plane.azimuth_deg:g}°")
    ax.set_ylabel("Height (km)")
    if not plane.curved:
        ax.set_xlim(0.0, plane.range_km)
        ax.set_ylim(0.0, plane.top_km)
        return
    depth = _GROUND_PART * float(np.ptp(plane._outline(0.0, plane.top_km)[:, 1]))
    line: dict[str, Any] = {"color": _style.SOFT_INK, "linewidth": 0.6}
    ax.fill(*plane._outline(-depth, 0.0).T, color=_style.GROUND, linewidth=0.0, zorder=1.5)
    ax.plot(*np.vstack([o := plane._outline(0.0, plane.top_km), o[:1]]).T, **line, zorder=2.5)
    along = np.linspace(0.0, plane.range_km, 200)
    text: dict[str, Any] = {
        "textcoords": "offset points",
        "va": "center",
        "fontsize": _style.setting("xtick.labelsize"),
        "annotation_clip": False,
    }
    start, stretch, gap = float(plane._angle(0.0)), plane.vertical_stretch, _style.points(1.0)
    for h in _ticks(plane.top_km, 4):
        if 0.0 < h < plane.top_km:
            ax.plot(*plane.xy(along, h), **line, alpha=0.35, zorder=2.5)
        back = np.array([-np.cos(start), stretch * np.sin(start)])
        x, y = 0.5 * gap * back / np.hypot(*back)
        ax.annotate(f"{h:g}", _pair(plane, 0.0, h), (x, y), ha="right", **text)
    for s in _ticks(plane.range_km, 6):
        ax.plot(*plane.xy(s, [-depth, 0.0]), color=_style.INK, linewidth=0.8, zorder=2.5)
        down = -np.array([np.sin(plane._angle(s)), stretch * np.cos(plane._angle(s))])
        x, y = gap * down / np.hypot(*down)
        ax.annotate(f"{s:g}", _pair(plane, s, -depth), (x, y), ha="center", **text)
    everything = plane._outline(-depth, plane.top_km)
    (left, low), (right, high) = np.min(everything, axis=0), np.max(everything, axis=0)
    ax.set_xlim(left, right)
    ax.set_ylim(low, high)
    ax.set_aspect(stretch)
    ax.set(xticks=[], yticks=[], facecolor="none")
    ax.spines[:].set_visible(False)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 1.8 * gap, 2.6 * gap


def _pixel_km(plane: SectionPlane, ax: Axes) -> float:
    """About the height of one pixel at the resolution of the figure."""
    box = ax.get_window_extent()
    if not plane.curved:
        return plane.top_km / float(box.height)
    wide, high = np.ptp(plane._outline(0.0, plane.top_km), axis=0)
    return float(max(wide / box.width / plane.vertical_stretch, high / box.height))


def _sample(
    plane: SectionPlane, medium: Medium, time_s: float, pixel_km: float, params: ParameterSet
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Edges in range and height, and the density of the cells.

    Near a thin layer a cell gets the largest density within half a pixel, so that the layer is not lost between cells or pixels.
    """
    s = np.linspace(0.0, plane.range_km, int(params.number("section_plot.range_cells")) + 1)
    h = np.linspace(0.0, plane.top_km, int(params.number("section_plot.height_cells")) + 1)
    lat, lon = plane.places(0.5 * (s[1:] + s[:-1]))
    middle, cell = 0.5 * (h[1:] + h[:-1]), h[1]
    ne = np.array(medium.state(lat, lon, middle[:, None], time_s).ne_m3)
    for layer in thin_layers(medium):
        n = int(min(np.ceil(2.0 * cell / layer.scale_km), params.number("section_plot.max_samples_per_cell")))
        rows = np.flatnonzero((h[1:] > layer.bottom_km) & (h[:-1] < layer.top_km))
        if n > 1 and rows.size:
            for part in (np.arange(n) + 0.5) / n:
                ne[rows] = np.fmax(ne[rows], medium.state(lat, lon, (h[rows] + part * cell)[:, None], time_s).ne_m3)
        half = int(np.ceil(0.5 * pixel_km / cell)) if layer.scale_km < pixel_km else 0
        if half and rows.size:
            near = slice(max(rows[0] - 2 * half, 0), rows[-1] + 2 * half + 1)
            around = maximum_filter1d(np.nan_to_num(ne[near], nan=0.0), 2 * half + 1, axis=0, mode="nearest")
            ne[near] = np.where(np.isfinite(ne[near]), around, np.nan)
    return s, h, ne


class _Shades(NamedTuple):
    """How a density is coloured: values with their scale and name, and the ends of the colour bar that need a point."""

    values: FloatArray
    norm: Any
    label: str
    extend: str


def _shades(ne: FloatArray, quantity: str, limits: tuple[float | None, float | None], params: ParameterSet) -> _Shades:
    colors = optional_import("matplotlib.colors", "plots")
    largest = float(np.nanmax(ne)) if np.isfinite(ne).any() else 0.0
    if quantity == "density":
        label, true = "Electron density (m$^{-3}$)", ne
        high = limits[1] if limits[1] is not None else largest or 1.0
        low = limits[0] if limits[0] is not None else high / 10.0 ** params.number("section_plot.density_decades")
        values, norm = np.where(ne < low, low, ne), colors.LogNorm(low, high)
    else:
        label, true = "Plasma frequency (MHz)", np.asarray(plasma_frequency_hz(ne)) / 1e6
        high = limits[1] if limits[1] is not None else float(plasma_frequency_hz(largest)) / 1e6 or 1.0
        low = limits[0] if limits[0] is not None else 0.0
        values, norm = true, colors.Normalize(low, high)
    shown = np.nan_to_num(true, nan=low)
    below, above = bool((shown < low * (1 - 1e-9)).any()), bool((shown > high * (1 + 1e-9)).any())
    extend = {(True, True): "both", (True, False): "min", (False, True): "max"}.get((below, above), "neither")
    return _Shades(values, norm, label, extend)


def plot_section(
    plane: SectionPlane,
    medium: Medium | None = None,
    *,
    rays: RayPath | Sequence[RayPath] = (),
    color_by: str | Sequence[npt.ArrayLike] | None = None,
    color_label: str | None = None,
    quantity: str = "plasma_frequency",
    time_s: float = 0.0,
    limits: tuple[float | None, float | None] = (None, None),
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw a medium in a vertical plane, and rays over it.

    Parameters
    ----------
    plane : SectionPlane
        Where the section is, and whether the Earth is drawn curved.
    medium : Medium, optional
        None draws the Earth and the scales only.
    rays : RayPath or sequence of RayPath
        Drawn by `plot_rays`; call that function for more settings.
    color_by, color_label : optional
        Colour along the rays, as in `plot_rays`.
    quantity : str
        ``"plasma_frequency"`` in MHz with even colours from 0, or ``"density"`` in m^-3 with logarithmic colours.
    limits : (float or None, float or None)
        Ends of the colours, in the unit of the colour bar.
    ax : matplotlib.axes.Axes, optional
        None makes a new figure. In a figure of your own use ``layout="constrained"``, which makes room for the colour bar and legend.

    Notes
    -----
    Places where the medium has no value (NaN: outside its grid) are grey. A layer that the medium declares as thin is always visible: it
    is drawn about one pixel high or more, with the largest density found there, so it can look thicker than it is.
    """
    _style.choice("quantity", quantity, QUANTITIES)
    params = params or default_parameters()
    ax = _axes(plane, ax, colorbar * ((medium is not None) + (color_by is not None)))
    _draw_frame(plane, ax)
    if medium is not None:
        s, h, ne = _sample(plane, medium, time_s, _pixel_km(plane, ax), params)
        shades = _shades(ne, quantity, limits, params)
        mesh = ax.pcolormesh(
            *plane.xy(s, h[:, None]),
            np.ma.masked_invalid(shades.values),
            norm=shades.norm,
            cmap=cmap or _style.sequential(),
            shading="flat",
            rasterized=True,
            zorder=1.0,
        )
        if not np.isfinite(ne).all():
            ax.scatter([], [], marker="s", color=_style.NO_DATA, label="outside the medium")
        if colorbar:
            _style.colorbar(ax, mesh, shades.label, extend=shades.extend)
    if isinstance(rays, RayPath) or len(rays):
        plot_rays(plane, rays, color_by=color_by, color_label=color_label, colorbar=colorbar, ax=ax, params=params)
    else:
        _style.legend_below(ax)
    return ax


class _Drawn(NamedTuple):
    """A ray in the plane: range, height and distance to the right, all in km."""

    range_km: FloatArray
    alt_km: FloatArray
    right_km: FloatArray
    inside: npt.NDArray[np.bool_]


def _projected(plane: SectionPlane, ray: RayPath) -> _Drawn:
    s, right = plane.project(ray.lat_deg, ray.lon_deg)
    h = ray.alt_km
    inside = (
        (s >= -_ROUNDING_KM) & (s <= plane.range_km + _ROUNDING_KM) & (h >= -_ROUNDING_KM) & (h <= plane.top_km + _ROUNDING_KM)
    )
    return _Drawn(s, h, right, inside)


def _end(plane: SectionPlane, ray: _Drawn) -> tuple[float, float, bool] | None:
    """Where the ray ends in the drawing, and whether that is its true end. None if it is not in the drawing."""
    if not ray.inside.any():
        return None
    i = int(np.flatnonzero(ray.inside)[-1])
    s, h = float(ray.range_km[i]), float(ray.alt_km[i])
    if i == ray.inside.size - 1:
        return s, h, True
    ds, dh = float(ray.range_km[i + 1]) - s, float(ray.alt_km[i + 1]) - h
    if not np.isfinite([ds, dh]).all():
        return s, h, False
    limits = [
        ((end if step > 0.0 else 0.0) - at) / step for at, step, end in ((s, ds, plane.range_km), (h, dh, plane.top_km)) if step
    ]
    part = float(np.clip(min(limits), 0.0, 1.0))
    return s + part * ds, h + part * dh, False


def _values_along(
    rays: Sequence[RayPath], drawn: Sequence[_Drawn], color_by: str | Sequence[npt.ArrayLike], color_label: str | None
) -> tuple[list[FloatArray], str]:
    if isinstance(color_by, str):
        _style.choice("color_by", color_by, tuple(ALONG_RAY))
        values = [d.right_km for d in drawn] if color_by == "sideways" else [getattr(r, f"{color_by}_km") for r in rays]
        return values, color_label or ALONG_RAY[color_by]
    if not color_label:
        raise InputError("color_label is needed with values of your own: say what they are and their unit")
    values = [np.asarray(v, dtype=float) for v in color_by]
    if [v.shape for v in values] != [r.lat_deg.shape for r in rays]:
        raise InputError("color_by needs one array for each ray, with one value for each of its points")
    return values, color_label


def _note(drawn: Sequence[_Drawn], params: ParameterSet) -> str | None:
    """What the drawing cannot show: how far rays are from the plane, and rays that are not in it at all."""
    lines = []
    seen = np.concatenate([d.right_km[d.inside] for d in drawn]) if drawn else np.zeros(0)
    if seen.size and (far := float(seen[np.argmax(np.abs(seen))])) and abs(far) > params.number("section_plot.sideways_note_km"):
        lines.append(f"rays are up to {abs(far):.3g} km to the {'right' if far > 0 else 'left'} of this plane")
    if missing := sum(not d.inside.any() for d in drawn):
        lines.append(f"{missing} of {len(drawn)} rays are not inside this drawing")
    return "\n".join(lines) or None


def plot_rays(
    plane: SectionPlane,
    rays: RayPath | Sequence[RayPath],
    *,
    color_by: str | Sequence[npt.ArrayLike] | None = None,
    color_label: str | None = None,
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    legend: bool = True,
    ax: Axes | None = None,
    params: ParameterSet | None = None,
) -> Axes:
    """Draw rays in a vertical plane, each moved straight across to it.

    How a ray ended shows in its colour, its line style and the marker at its end, and the legend counts the rays of each kind. An open
    marker is where a ray leaves the drawing before its end.

    Parameters
    ----------
    plane : SectionPlane
        The plane already drawn in ``ax`` by `plot_section`; without ``ax`` its Earth and scales are drawn first.
    rays : RayPath or sequence of RayPath
        Their points are joined by straight lines.
    color_by : str or sequence of arrays, optional
        Colour along the rays: ``"group_path"``, ``"phase_path"``, ``"ray_length"``, ``"sideways"`` (distance from the plane), or one
        array for each ray with a value at each point, such as ``AbsorptionResult.cumulative_db``. The marker at the end then tells how
        the ray ended.
    color_label : str, optional
        Name and unit for the colour bar; needed for arrays.
    legend : bool
        The legend also says how far rays are from the plane, if that is more than ``section_plot.sideways_note_km``. `SectionPlane.project`
        gives the distance of every point.
    """
    params = params or default_parameters()
    rays = [rays] if isinstance(rays, RayPath) else list(rays)
    drawn = [_projected(plane, r) for r in rays]
    values, label = _values_along(rays, drawn, color_by, color_label) if color_by is not None else (None, "")
    if ax is None:
        ax = _axes(plane, None, int(colorbar and color_by is not None))
        _draw_frame(plane, ax)
    width = _style.setting("lines.linewidth")
    clip = optional_import("matplotlib.patches", "plots").Polygon(plane._outline(0.0, plane.top_km), transform=ax.transData)
    lines = [plane.xy(d.range_km, d.alt_km) for d in drawn]
    if values is None:
        for ray, (x, y) in zip(rays, lines, strict=True):
            mark = _style.STATUSES[ray.status]
            ax.plot(x, y, color="white", linewidth=width + 1.0, zorder=3.0, clip_path=clip)
            ax.plot(x, y, color=mark.color, linestyle=mark.line, linewidth=width, zorder=3.1, clip_path=clip)
    elif rays:
        shades = _colored_lines(ax, lines, values, clip, _ray_colors(values, color_by == "sideways", cmap))
        if colorbar:
            _style.colorbar(ax, shades, label)
    _draw_ends(ax, plane, rays, drawn, plain=values is not None)
    if legend:
        _style.legend_below(ax, title=_note(drawn, params))
    return ax


def _ray_colors(values: Sequence[FloatArray], signed: bool, cmap: str | Colormap | None) -> dict[str, Any]:
    """Colour scale over the finite values of all rays."""
    known = np.concatenate([v[np.isfinite(v)] for v in values])
    low, high = (float(np.min(known)), float(np.max(known))) if known.size else (0.0, 1.0)
    if signed:
        high = max(abs(low), abs(high)) or 1.0
        low = -high
    norm = optional_import("matplotlib.colors", "plots").Normalize(low, high)
    return {"norm": norm, "cmap": cmap or (_style.diverging() if signed else _style.ray_ramp())}


def _colored_lines(
    ax: Axes, lines: Sequence[tuple[FloatArray, FloatArray]], values: Sequence[FloatArray], clip: Any, colors: dict[str, Any]
) -> Any:
    """Lines whose colour follows a quantity, on a thin dark line that keeps light colours visible."""
    pieces, shades, width = [], [], _style.setting("lines.linewidth")
    for (x, y), v in zip(lines, values, strict=True):
        ax.plot(x, y, color=_style.INK, linewidth=width + 1.4, zorder=3.0, clip_path=clip, solid_capstyle="butt")
        p = np.stack([x, y], axis=-1)
        pieces.append(np.stack([p[:-1], p[1:]], axis=1))
        shades.append(0.5 * (v[:-1] + v[1:]))
    collection = optional_import("matplotlib.collections", "plots").LineCollection(
        np.concatenate(pieces), linewidths=width + 0.4, capstyle="butt", zorder=3.1, **colors
    )
    collection.set_array(np.ma.masked_invalid(np.concatenate(shades)))
    ax.add_collection(collection, autolim=False)
    collection.set_clip_path(clip)
    return collection


def _draw_ends(ax: Axes, plane: SectionPlane, rays: Sequence[RayPath], drawn: Sequence[_Drawn], *, plain: bool) -> None:
    """Markers at the ends, and one line for each kind in the legend."""
    cut, width = False, _style.setting("lines.linewidth")
    for status, mark in _style.STATUSES.items():
        ends = [
            (plane.xy(e[0], e[1]), e[2]) for r, d in zip(rays, drawn, strict=True) if r.status is status and (e := _end(plane, d))
        ]
        if not ends:
            continue
        color = _style.INK if plain else mark.color
        look: dict[str, Any] = {
            "marker": mark.marker,
            "markersize": _style.setting("lines.markersize"),
            "markeredgewidth": 0.8,
            "color": color,
        }
        for true_end in (True, False):
            at = [xy for xy, whole in ends if whole is true_end]
            if not at:  # an empty line would still take part in the layout, at the corner of the figure
                continue
            face, edge = (color, "white") if true_end else ("white", color)
            ax.plot(
                [float(x) for x, _ in at],
                [float(y) for _, y in at],
                **look,
                linestyle="none",
                markerfacecolor=face,
                markeredgecolor=edge,
                clip_on=False,
                zorder=4.0,
            )
            cut = cut or not true_end
        line = "none" if plain else mark.line
        ax.plot([], [], **look, markeredgecolor="white", linestyle=line, linewidth=width, label=f"{mark.label} ({len(ends)})")
    if cut:
        ax.plot(
            [],
            [],
            "o",
            color=_style.INK,
            markerfacecolor="white",
            label="open: goes on outside",
        )


__all__ = ["ALONG_RAY", "QUANTITIES", "SectionPlane", "plot_rays", "plot_section"]
