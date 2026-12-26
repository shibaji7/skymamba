# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Virtual height against frequency."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..contracts import FloatArray, Mode
from ..errors import InputError
from . import _style

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_MARKS = 12  # markers on a trace, about


def _marked(known: npt.NDArray[np.bool_]) -> list[int]:
    """Points that get a marker: a few along the trace, and every point without a neighbour, which a line would not show."""
    padded = np.concatenate([[False], known, [False]])
    alone = known & ~padded[:-2] & ~padded[2:]
    some = np.flatnonzero(known)
    every = max(some.size // _MARKS, 1)
    return sorted({*some[every // 2 :: every].tolist(), *np.flatnonzero(alone).tolist()})


def plot_ionogram(
    freqs_hz: npt.ArrayLike,
    virtual_height_km: Mapping[Mode, npt.ArrayLike],
    *,
    max_height_km: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Draw the traces of an ionogram.

    Parameters
    ----------
    freqs_hz : array_like
        Sounding frequencies, increasing, Hz.
    virtual_height_km : mapping
        One array for each mode, with one height for each frequency. NaN (no echo) stays a gap: nothing is drawn across it.
    max_height_km : float, optional
        Top of the height axis. Near a critical frequency virtual heights have no limit.
    """
    freq = _style.one_dimensional("freqs_hz", freqs_hz)
    traces: dict[Mode, FloatArray] = {Mode(m): np.asarray(h, dtype=float) for m, h in virtual_height_km.items()}
    if not traces:
        raise InputError("there are no traces to draw")
    if bad := [f"{m}: {h.shape}" for m, h in traces.items() if h.shape != freq.shape]:
        raise InputError(f"every trace needs the shape {freq.shape} of freqs_hz, got {', '.join(bad)}")
    ax = _style.axes(ax)
    for mode, height in traces.items():
        mark, known = _style.MODES[mode], np.isfinite(height)
        ax.plot(
            freq / 1e6,
            np.where(known, height, np.nan),
            color=mark.color,
            marker=mark.marker,
            markevery=_marked(known),
            markerfacecolor="white",
            label=mark.label if known.any() else f"{mark.label}: no echo",
        )
    margin = 0.02 * float(freq[-1] - freq[0]) or 0.05 * float(freq[0])
    ax.set_xlim((freq[0] - margin) / 1e6, (freq[-1] + margin) / 1e6)
    ax.set_ylim(0.0, max_height_km)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Virtual height (km)")
    ax.legend(frameon=False)
    return ax


__all__ = ["plot_ionogram"]
