# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Colours, marks and small helpers of the figures. Nothing here changes the settings of matplotlib unless the caller asks for it.

The colours of modes and of ray endings were checked with simulated protanopia and deuteranopia, and each also has its own line style or
marker. The colour scales are single-hue ramps with even steps of lightness (OKLab), so they survive grey printing.
"""

from __future__ import annotations

import functools
import weakref
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Mode, RayStatus
from ..errors import InputError
from ..optional import optional_import

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap

INK = "#191919"
SOFT_INK = "#666666"
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#a03ca0"
NO_DATA = "#cfcfcf"
GROUND = "#a89f91"

COLUMN_IN = 3.5  # one column of a journal page
PAGE_IN = 7.2
_BAR_IN = 0.1  # thickness of a colour bar


class Mark(NamedTuple):
    """How one kind of line is drawn and named."""

    label: str
    color: str
    line: Any
    marker: str


MODES = {
    Mode.O: Mark("O mode", BLUE, "-", "o"),
    Mode.X: Mark("X mode", VERMILION, (0, (4, 2)), "x"),
    Mode.ISOTROPIC: Mark("no magnetic field", GREEN, (0, (1, 1.2)), "s"),
}

STATUSES = {
    RayStatus.GROUND: Mark("landed", INK, "-", "v"),
    RayStatus.TARGET_HEIGHT: Mark("reached target height", GREEN, "-", "D"),
    RayStatus.REFLECTED: Mark("reflected", GREEN, (0, (6, 2)), "o"),
    RayStatus.PENETRATED: Mark("escaped at the top", VERMILION, (0, (5, 2)), "^"),
    RayStatus.LEFT_GRID: Mark("left at a side", VERMILION, (0, (5, 1.5, 1, 1.5)), ">"),
    RayStatus.MAX_LENGTH: Mark("path limit reached", PURPLE, (0, (1, 1.2)), "s"),
    RayStatus.FAILED: Mark("solver stopped", PURPLE, (0, (3, 1, 1, 1, 1, 1)), "X"),
}


def pyplot() -> Any:
    """`matplotlib.pyplot`, or `skymamba.errors.MissingDependencyError` with the command that installs it."""
    return optional_import("matplotlib.pyplot", "plots")


def style(width: str = "column") -> AbstractContextManager[None]:
    """Settings for print, for use in a ``with`` block; the earlier settings come back at its end.

    .. code-block:: python

        with plots.style("column"):
            ax = plots.plot_section(plane, medium)
            ax.figure.savefig("section.pdf")

    ``width`` is ``"column"`` (3.5 inches) or ``"page"`` (7.2 inches). Nothing in this package calls it for you.
    """
    widths = {"column": (COLUMN_IN, 2.7), "page": (PAGE_IN, 3.6)}
    if width not in widths:
        raise InputError(f"width must be 'column' or 'page', got {width!r}")
    settings = {
        "figure.figsize": widths[width],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "legend.title_fontsize": 7.0,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.dpi": 300.0,
        "pdf.fonttype": 42,  # text stays text
    }
    context: AbstractContextManager[None] = optional_import("matplotlib", "plots").rc_context(settings)
    return context


def axes(ax: Axes | None, **figure: Any) -> Axes:
    """``ax``, or the axes of a new figure, of the size set in matplotlib unless ``figsize`` is given."""
    plt = pyplot()
    if ax is not None:
        return ax
    new: Axes = plt.subplots(**{"layout": "constrained", **figure})[1]
    return new


def points(relative: float) -> float:
    """Size in points of ``relative`` times the font size of the tick labels."""
    prop = optional_import("matplotlib.font_manager", "plots").FontProperties(size=setting("xtick.labelsize"))
    return relative * float(prop.get_size_in_points())


def setting(name: str) -> Any:
    """One setting of matplotlib, as it is now."""
    return optional_import("matplotlib", "plots").rcParams[name]


def legend_below(ax: Axes, *, title: str | None = None, below: float = 4.1, columns: int = 2) -> None:
    """Legend of everything labelled in ``ax``, under the axis label (``below`` is in font sizes), so that it never covers data."""
    transforms = optional_import("matplotlib.transforms", "plots")
    handles, labels = ax.get_legend_handles_labels()
    if not handles and not title:
        return
    down = transforms.ScaledTranslation(0.0, -points(below) / 72.0, ax.get_figure(root=True).dpi_scale_trans)  # type: ignore[union-attr]
    ax.legend(
        handles,
        labels,
        title=title,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=ax.transAxes + down,
        borderaxespad=0.0,
        ncols=columns,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.2,
    )


def colorbar(ax: Axes, mappable: Any, label: str, location: str = "top", extend: str = "neither") -> None:
    """Colour bar beside ``ax``. The figure should use the constrained layout, as new figures of this package do."""
    figure = ax.get_figure()
    assert figure is not None  # an Axes always has one; for the type checker
    length = 0.75 * float(ax.get_figure(root=True).get_figwidth()) * float(ax.get_position(original=True).width)  # type: ignore[union-attr]
    bar = figure.colorbar(
        mappable, ax=ax, location=location, extend=extend, label=label, aspect=max(length / _BAR_IN, 8.0), pad=0.02
    )
    bar.outline.set_visible(False)


_BARS: weakref.WeakKeyDictionary[Axes, list[tuple[Any, str, str, Sequence[float] | None]]] = weakref.WeakKeyDictionary()


def colorbar_in_a_row(ax: Axes, mappable: Any, label: str, extend: str = "neither", steps: Sequence[float] | None = None) -> None:
    """Colour bar above ``ax``, in one row with those that are there already, so that several take no more height than one.

    ``steps`` are the steps between its numbers that are allowed, from 1 to 10, times any power of ten.
    """
    row = _BARS.setdefault(ax, [])
    row.append((mappable, label, extend, steps))
    for child in [c for c in ax.child_axes if c.get_label() == "skymamba colour bar"]:
        child.remove()
    figure = ax.get_figure()
    assert figure is not None  # an Axes always has one; for the type checker
    box, size = ax.get_position(original=True), ax.get_figure(root=True).get_size_inches()  # type: ignore[union-attr]
    high, gap = 0.7 * _BAR_IN / float(box.height * size[1]), 0.06
    wide = (0.92 - gap * (len(row) - 1)) / max(len(row), 2)
    few = max(2, int(wide * float(box.width * size[0]) / (6.0 * points(1.0) / 72.0)))  # steps that leave room for the numbers
    first = 0.5 - 0.5 * (wide * len(row) + gap * (len(row) - 1))
    for i, (shown, name, ends, allowed) in enumerate(row):
        inset = ax.inset_axes((first + i * (wide + gap), 1.0 + 0.5 * high, wide, high), label="skymamba colour bar")
        bar = figure.colorbar(shown, cax=inset, orientation="horizontal", extend=ends)
        bar.outline.set_visible(False)
        inset.xaxis.set_ticks_position("top")
        inset.xaxis.set_label_position("top")
        inset.set_xlabel(name, fontsize=setting("xtick.labelsize"), labelpad=2.0)
        inset.xaxis.set_major_locator(
            optional_import("matplotlib.ticker", "plots").MaxNLocator(min(few, 5), steps=allowed)
        ) if not _is_log(shown) else None
        inset.tick_params(length=2.0, pad=1.0)


def _is_log(mappable: Any) -> bool:
    return isinstance(mappable.norm, optional_import("matplotlib.colors", "plots").LogNorm)


def _linear(hexadecimal: str) -> FloatArray:
    rgb = np.array([int(hexadecimal[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.asarray(np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4))  # noqa: PLR2004 (sRGB, IEC 61966-2-1)


# Linear sRGB to OKLab: B. Ottosson 2020, "A perceptual color space for image processing"
_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


@functools.cache
def ramp(*colors: str) -> Colormap:
    """Colour scale through the given colours, in even steps of OKLab between each two; grey where there is no value."""
    lab = np.array([_LAB @ np.cbrt(_LMS @ _linear(c)) for c in colors])
    at = np.linspace(0.0, len(colors) - 1.0, 256)
    path = np.stack([np.interp(at, np.arange(len(colors)), lab[:, i]) for i in range(3)])
    rgb = np.clip(np.linalg.solve(_LMS, np.linalg.solve(_LAB, path) ** 3), 0.0, 1.0).T
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)  # noqa: PLR2004
    made: Colormap = optional_import("matplotlib.colors", "plots").ListedColormap(rgb, name="skymamba").with_extremes(bad=NO_DATA)
    return made


def sequential() -> Colormap:
    """Blue, light to dark: densities, losses, amplitudes."""
    return ramp("#f1f6fd", "#0e3d7e")


def power_colors() -> Colormap:
    """Orange, pale to dark: power over grey land, pale blue sea and white."""
    return ramp("#fdd9bd", "#fba25c", "#e2640e", "#a63a03", "#5c2002")


def ray_ramp() -> Colormap:
    """Orange, light to dark: a quantity along rays that are drawn over the blue scale."""
    return ramp("#ffe3b8", "#7a2600")


def diverging() -> Colormap:
    """Purple, grey, orange: signed quantities, with zero in the middle."""
    return ramp("#542788", "#efefef", "#b35806")


def density_colors() -> Colormap:
    """Deep blue, teal, green, yellow, pale yellow: densities behind dark or white rays, as in three dimensions."""
    return ramp("#0b0b8c", "#0a4fd0", "#0a8c9e", "#1f9e4a", "#7cc242", "#e8e01a", "#fffbd2")


def height_colors() -> Colormap:
    """Cream, orange, magenta, deep purple: the height of a surface, next to `density_colors`."""
    return ramp("#fdf2c4", "#f6c17a", "#ee8a5f", "#d9467d", "#a32a92", "#5b2a8c", "#272773")


def one_dimensional(name: str, values: npt.ArrayLike, least: int = 1) -> FloatArray:
    """``values`` as an increasing axis without NaN."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size < least or not np.isfinite(a).all() or not (np.diff(a) > 0.0).all():
        raise InputError(f"{name} must be one-dimensional, finite and increasing, with at least {least} values")
    return a


def edges(centres: FloatArray) -> FloatArray:
    """Cell edges halfway between the centres; the outer cells are symmetric."""
    middle = 0.5 * (centres[1:] + centres[:-1])
    return np.concatenate([[1.5 * centres[0] - 0.5 * centres[1]], middle, [1.5 * centres[-1] - 0.5 * centres[-2]]])


def choice(name: str, value: str, allowed: Sequence[str]) -> None:
    """Raise unless ``value`` is one of ``allowed``."""
    if value not in allowed:
        raise InputError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
