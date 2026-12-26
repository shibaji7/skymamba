# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Several hops: a ray that lands is reflected by the ground and traced again.

The ground is a smooth sphere, so the reflection is specular in the local horizontal plane: the next hop leaves the landing point with the
arrival azimuth, and with an elevation equal to the angle of arrival. Each hop is a new call of the tracer from the true landing point, so
the medium is sampled where the wave really is.

**O and X at the ground.** The ground sends each of the two waves up as a sum of both. So a ray may be O on one hop and X on the next: give
a tracer for each hop. What each reflection costs, `ground_loss_db` tells: the part of the power that the ground takes, and the part that
goes away as the other wave (`skymamba.physics.ground`). It is not part of the path.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ..contracts import FloatArray, Medium, Mode, RayPath
from ..errors import GridError, InputError
from ..parameters import ParameterSet, default_parameters
from ..physics.ground import Ground, reflected_share
from . import _geometry as geo

TraceFunction = Callable[..., RayPath | Sequence[RayPath]]
"""Called as ``trace_fn(medium, freq_hz, elevation_deg, azimuth_deg, tx_lat_deg=, tx_lon_deg=, **options)``."""

_VERTICAL = 1e-9
"""Horizontal part of a unit vector below which the azimuth is rounding noise."""
_NOTHING = 1e-30
"""Share of the power that stands for none, 300 dB."""


def _one(result: RayPath | Sequence[RayPath]) -> RayPath:
    rays = [result] if isinstance(result, RayPath) else list(result)
    if len(rays) != 1:
        raise InputError(f"multihop follows one ray, but the tracer returned {len(rays)}")
    return rays[0]


def _tracers(trace_fn: TraceFunction | Sequence[TraceFunction], hops: int) -> list[TraceFunction]:
    """The tracer of each hop."""
    if callable(trace_fn):
        return [trace_fn] * hops
    if len(trace_fn) < hops:
        raise InputError(f"{hops} hops need as many tracers, got {len(trace_fn)}")
    return list(trace_fn)


def ground_reflection(hop: RayPath, azimuth_deg: float) -> tuple[float, float]:
    """Elevation and azimuth after specular reflection where ``hop`` landed; a vertical ray keeps ``azimuth_deg``."""
    east, north, up = hop.direction[-1]
    level = float(np.hypot(east, north))
    azimuth = azimuth_deg if level < _VERTICAL else float(np.degrees(np.arctan2(east, north)) % 360.0)
    return float(np.degrees(np.arctan2(-up, level))), azimuth


def _after(previous: RayPath, hop: RayPath, number: int) -> RayPath:
    """The hop with its paths counted from the first transmitter."""
    return replace(
        hop,
        ray_length_km=hop.ray_length_km + previous.ray_length_km[-1],
        group_path_km=hop.group_path_km + previous.group_path_km[-1],
        phase_path_km=hop.phase_path_km + previous.phase_path_km[-1],
        meta={**hop.meta, "hop": number},
    )


def multihop(
    trace_fn: TraceFunction | Sequence[TraceFunction],
    medium: Medium,
    freq_hz: float,
    elevation_deg: float,
    azimuth_deg: float,
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    max_hops: int,
    **options: Any,
) -> list[RayPath]:
    """Follow one ray over up to ``max_hops`` hops.

    Parameters
    ----------
    trace_fn
        Any tracer called like `skymamba.raytrace.ray2d.trace_plane`, returning one `RayPath` or a list with one. Or one tracer for each
        hop: ``[partial(trace, mode=Mode.O), partial(trace, mode=Mode.X)]`` with `skymamba.raytrace.magnetoionic.trace` for a wave that
        is O on the first hop and X on the second.
    medium, freq_hz, elevation_deg, azimuth_deg, tx_lat_deg, tx_lon_deg
        Passed to the tracer for the first hop.
    max_hops
        Largest number of hops, a whole number.
    options
        Further keywords of the tracer, the same for every hop (a limit on the path length holds for each hop). ``tx_alt_km`` is used for
        the first hop only.

    Returns
    -------
    list of RayPath
        One per hop, in order. Group, phase and geometric path are counted from the first transmitter. ``meta["hop"]`` counts from 1; the
        rest of ``meta`` belongs to that hop. The list ends with the first hop that does not land.
    """
    if isinstance(max_hops, bool) or not isinstance(max_hops, int | np.integer) or max_hops < 1:
        raise InputError(f"max_hops must be a whole number of at least 1, got {max_hops!r}")
    tracers = _tracers(trace_fn, int(max_hops))
    hop = _one(tracers[0](medium, freq_hz, elevation_deg, azimuth_deg, tx_lat_deg=tx_lat_deg, tx_lon_deg=tx_lon_deg, **options))
    hops = [replace(hop, meta={**hop.meta, "hop": 1})]
    options.pop("tx_alt_km", None)
    azimuth = azimuth_deg
    while len(hops) < max_hops and hops[-1].landed:
        last = hops[-1]
        elevation, azimuth = ground_reflection(last, azimuth)
        lat, lon = float(last.lat_deg[-1]), float(last.lon_deg[-1])
        hop = _one(tracers[len(hops)](medium, freq_hz, elevation, azimuth, tx_lat_deg=lat, tx_lon_deg=lon, **options))
        hops.append(_after(last, hop, len(hops) + 1))
    return hops


def multihop_each(
    trace_fn: TraceFunction | Sequence[TraceFunction],
    medium: Medium,
    freq_hz: Sequence[float],
    elevation_deg: Sequence[float],
    azimuth_deg: float | Sequence[float],
    *,
    tx_lat_deg: float,
    tx_lon_deg: float,
    max_hops: Sequence[int],
    **options: Any,
) -> list[list[RayPath]]:
    """Follow many rays from one transmitter over several hops: the first hops in one call of the tracer, then the second ones, and so on.

    Parameters
    ----------
    trace_fn
        A tracer that takes a sequence for every number, and returns one `RayPath` for each entry:
        `skymamba.raytrace.ray2d.trace_each`, or `skymamba.raytrace.magnetoionic.trace_many` with a ``mode`` among the options.
        Or one tracer for each hop.
    medium, tx_lat_deg, tx_lon_deg
        The same for all rays.
    freq_hz, elevation_deg, max_hops
        One entry for each ray.
    azimuth_deg
        One entry for each ray, or one number for all.
    options
        Further keywords of the tracer, the same for every hop.

    Returns
    -------
    list of list of RayPath
        For each ray what `multihop` gives.
    """
    out: list[list[RayPath]] = [[] for _ in elevation_deg]
    tracers = _tracers(trace_fn, max(max_hops, default=0))
    done = 0
    azimuths = np.broadcast_to(np.asarray(azimuth_deg, dtype=float), len(out)).tolist()
    after = {i: (float(el), azimuths[i], float(tx_lat_deg), float(tx_lon_deg)) for i, el in enumerate(elevation_deg)}
    while after:
        elevation, azimuth, lat, lon = zip(*after.values(), strict=True)
        freq = [freq_hz[i] for i in after]
        rays = tracers[done](medium, freq, elevation, azimuth, tx_lat_deg=lat, tx_lon_deg=lon, **options)
        going = {}
        for (i, start), ray in zip(after.items(), [rays] if isinstance(rays, RayPath) else rays, strict=True):
            hops = out[i]
            hops.append(_after(hops[-1], ray, len(hops) + 1) if hops else replace(ray, meta={**ray.meta, "hop": 1}))
            if ray.landed and len(hops) < max_hops[i]:
                going[i] = (*ground_reflection(ray, start[1]), float(ray.lat_deg[-1]), float(ray.lon_deg[-1]))
        after, done = going, done + 1
    return out


def _field_above(medium: Medium, hop: RayPath, end: int, height_km: float, time_s: float) -> FloatArray:
    """Magnetic field (Cartesian), where a ray last passes a height before its end (``end`` -1), or first after its start (0).

    That of its highest point if it stays below, and of the lowest point where the medium knows the field if it does not begin there.
    """
    alt = hop.alt_km[::-1] if end else hop.alt_km
    lat, lon = (v[::-1] if end else v for v in (hop.lat_deg, hop.lon_deg))
    top = int(np.argmax(alt))
    k = int(np.argmax(alt >= height_km)) if alt[top] >= height_km else top
    where = [(lat[i], lon[i], alt[i]) for i in range(k, top + 1)]
    if k > 0 and alt[k] > height_km:
        part = (height_km - alt[k - 1]) / (alt[k] - alt[k - 1])
        where.insert(0, tuple(v[k - 1] + part * (v[k] - v[k - 1]) for v in (lat, lon, alt)))
    points = np.array(where)
    b_t = medium.state(points[:, 0], points[:, 1], points[:, 2], time_s).b_t
    if b_t is None:
        raise InputError("O and X at the ground need the magnetic field: the medium gives none (b_t)")
    known = np.flatnonzero(np.isfinite(b_t).all(axis=1))
    if not known.size:
        raise GridError("the medium does not know the magnetic field on the way of the ray")
    i = int(known[0])
    return geo.enu_to_cartesian(b_t[i], geo.enu_basis(points[i, 0], points[i, 1]))


def ground_loss_db(
    medium: Medium,
    hops: Sequence[RayPath],
    ground: Ground | str,
    *,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> float:
    """What the reflections between hops of O and X rays cost, dB, one way: 0 for one hop.

    Parameters
    ----------
    medium
        The ionosphere, with a magnetic field.
    hops
        The hops of one ray, as from `multihop`: each O or X.
    ground
        One of `skymamba.physics.ground.KINDS`, or a `skymamba.physics.ground.Ground`. The same for all reflections.
    time_s
        Time given to the medium.
    params
        Settings ``ground.*`` (None: the shipped ones).

    Returns
    -------
    float
        ``-10 log10`` of the part of the power that comes down as the wave of one hop and goes up as that of the next. The rest is taken by
        the ground, or goes up as the other wave.
    """
    p = default_parameters() if params is None else params
    what, height = Ground.of(ground, p), p.number("ground.limiting_height_km")
    if any(h.mode not in (Mode.O, Mode.X) for h in hops):
        raise InputError("the loss at the ground is for rays of the O and X waves")
    if not all(h.landed for h in hops[:-1]):
        raise InputError("only the last hop may end above the ground")
    total = 0.0
    for before, after in itertools.pairwise(hops):
        basis = geo.enu_basis(before.lat_deg[-1], before.lon_deg[-1])
        share = reflected_share(
            before.freq_hz,
            geo.enu_to_cartesian(before.direction[-1], basis),
            basis[2],
            what,
            b_down_t=_field_above(medium, before, -1, height, time_s),
            b_up_t=_field_above(medium, after, 0, height, time_s),
            arrives=before.mode,
            leaves=after.mode,
        )
        total += -10.0 * float(np.log10(max(share, _NOTHING)))
    return total


__all__ = ["TraceFunction", "ground_loss_db", "ground_reflection", "multihop", "multihop_each"]
