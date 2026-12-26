# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Names of layers: E, Es (thin, below the top of the E region) and F."""

from __future__ import annotations

import enum
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.signal import find_peaks, peak_widths

from ..contracts import FloatArray, Medium, thin_layers
from ..ionosphere.structures.sporadic_e import SlopingLayer
from ..parameters import ParameterSet
from ._common import positive, require_known

_EDGE_WIDTHS = 1.7
"""Edges of a thin layer, in full widths from its peak: a sech^2 shape has fallen to 1 % there."""
_PER_SCALE = 0.25


class Layer(enum.StrEnum):
    """Where a wave is reflected."""

    E = "E"
    ES = "Es"
    F = "F"


class Peak(NamedTuple):
    """One maximum of the density."""

    alt_km: float
    bottom_km: float
    top_km: float
    layer: Layer


def _heights(
    medium: Medium, lat_deg: FloatArray, lon_deg: FloatArray, time_s: float, step_km: float, top_km: float
) -> FloatArray:
    """Heights to read above each place (rows), closer in declared thin layers. One row if they are the same everywhere."""
    parts, tilted = [np.arange(0.0, top_km + step_km, step_km)], []
    for t in thin_layers(medium):
        step = _PER_SCALE * t.scale_km
        if step >= step_km:
            continue
        if isinstance(t, SlopingLayer):
            bottom, top, _ = t.above(lat_deg, lon_deg, time_s)
            count = int(np.ceil(float(np.max(top - bottom)) / step)) + 1
            tilted.append(np.maximum(bottom[:, None] + step * np.arange(count), 0.0))
        else:
            parts.append(np.arange(t.bottom_km, t.top_km + step, step))
    level = np.unique(np.concatenate(parts))
    if not tilted:
        return level[None, :]
    return np.sort(np.concatenate([np.broadcast_to(level, (lat_deg.size, level.size)), *tilted], axis=1), axis=1)


def _peaks_of(alt: FloatArray, ne: FloatArray, params: ParameterSet) -> list[Peak]:
    """Maxima of one profile from the ground up. Above the top of the medium (NaN) there is nothing."""
    e_top, thin = (positive(params, f"sounding_layers.{n}") for n in ("e_top_km", "es_max_thickness_km"))
    ne = np.where(np.isfinite(ne), ne, 0.0)
    at, about = find_peaks(ne, prominence=0.0)
    keep = about["prominences"] > positive(params, "sounding_layers.min_prominence") * ne[at]
    at = at[keep]
    left, right = peak_widths(ne, at, rel_height=0.5, prominence_data=tuple(v[keep] for v in about.values()))[2:]
    out = []
    for i, a, b in zip(at, left, right, strict=True):
        h, low, high = float(alt[i]), *(float(np.interp(x, np.arange(alt.size), alt)) for x in (a, b))
        layer = Layer.F if h > e_top else (Layer.ES if high - low < thin else Layer.E)
        out.append(Peak(h, h - 2.0 * _EDGE_WIDTHS * (h - low), h + 2.0 * _EDGE_WIDTHS * (high - h), layer))
    return out


def peaks_above(
    medium: Medium, lat_deg: float, lon_deg: float, time_s: float, params: ParameterSet, *, step_km: float
) -> list[Peak]:
    """Maxima of the density above one place, from the ground up."""
    require_known(medium, lat_deg, lon_deg, time_s, "place")
    top = positive(params, "sounding_layers.top_km")
    alt = _heights(medium, np.array([lat_deg]), np.array([lon_deg]), time_s, step_km, top)[0]
    return _peaks_of(alt, medium.state(lat_deg, lon_deg, alt, time_s).ne_m3, params)


def _named(turned_km: float, peaks: list[Peak], e_top_km: float) -> Layer:
    inside = [p for p in peaks if p.layer is Layer.ES and p.bottom_km <= turned_km <= p.top_km]
    if inside:
        return Layer.ES
    above = [p.layer for p in peaks if p.layer is not Layer.ES and p.alt_km >= turned_km]
    return above[0] if above else (Layer.E if turned_km <= e_top_km else Layer.F)


def layers_of(
    medium: Medium, lat_deg: FloatArray, lon_deg: FloatArray, turned_km: FloatArray, time_s: float, params: ParameterSet
) -> npt.NDArray[np.object_]:
    """Name the layer in which waves turned at the given places: the thin layer they turned inside, or else the next maximum above."""
    step, top = (positive(params, f"sounding_layers.{n}") for n in ("scan_step_km", "top_km"))
    alt = _heights(medium, lat_deg, lon_deg, time_s, step, top)
    ne = medium.state(lat_deg[:, None], lon_deg[:, None], alt, time_s).ne_m3
    for i in np.flatnonzero(~np.isfinite(ne[:, 0]))[:1].tolist():
        require_known(medium, float(lat_deg[i]), float(lon_deg[i]), time_s, "place")
    alt = np.broadcast_to(alt, ne.shape)
    e_top = positive(params, "sounding_layers.e_top_km")
    out = np.empty(turned_km.size, dtype=object)
    known: dict[bytes, list[Peak]] = {}  # a layered medium has one profile for all rays
    for i, h in enumerate(turned_km):
        key = alt[i].tobytes() + ne[i].tobytes()
        if key not in known:
            known[key] = _peaks_of(alt[i], ne[i], params)
        out[i] = _named(float(h), known[key], e_top)
    return out


__all__ = ["Layer", "Peak", "layers_of", "peaks_above"]
