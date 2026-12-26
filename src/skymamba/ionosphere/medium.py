# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Ionospheres given by numbers on a grid: `GridMedium` (3D, with time), `ProfileMedium` (height only), `SliceMedium` (a vertical plane).

How the density is interpolated
-------------------------------
The logarithm of the density is interpolated with piecewise cubics in every direction (`skymamba.tools.interp.HermiteTable`). The density
is then positive between nodes with density, its gradient is continuous, and the gradient returned is the exact derivative of the density
returned.

- On a smooth layer the error falls as the fourth power of the grid step (gradient: third power). A Chapman layer with levels every
  10 km comes back within 4e-6 of its peak, and within 0.1 % of itself down to 1e8 m^-3; the same cubic spline through the density
  itself has errors of 2.5 % there and goes negative.
- At a sharp edge a plain spline overshoots: a wall from 1e12 to 1e9 m^-3 between two nodes gives 110 % too much beside the wall
  (11 % if the density itself is interpolated, which also goes negative). The slopes are therefore limited. Along a grid line the
  density stays between the two levels of a cell, except beside a peak that the grid resolves: a peak between two levels is higher than
  both. That bulge is at most a quarter of the larger change of the logarithm at either level (to the levels next to it), and there is
  none where that change is ``density_grid.smooth_peak_ratio`` or more; so never more than 2^(1/4) = 1.19 times the larger level (1.14 in
  random profiles), whatever the spacing. End cells follow the same rule; with two or three levels an end level adds no bulge.
  The price: where neighbouring steps differ by more than 1.6 times (1.28 where an end cell is the wider), a smooth peak in the wider
  cell is flattened and the error there falls only as the second power.
- Between grid lines the bound does not hold for walls that the grid does not resolve. The largest density found, over the largest on
  the grid, for bubbles 10 to 1000 times less dense than their surroundings: walls along the magnetic field 1.12 with 2 grid points
  across the wall, 1.04 with 3, 1.01 with 4; walls oblique to all axes 1.30 with 2 and 1.05 with 4. Put at least 4 grid points across a
  wall. (Random steps from node to node: 1.6 for a factor of 100, 2.2 for 1000.)

Zeros
-----
A node with no density (``density_grid.floor_ne_m3`` or less) has no logarithm. It is left out: the slopes at the nodes with density come
only from the other nodes with density that are connected to them, so a run of zeros at the bottom of a column is the same as a grid that
starts above it, and a hole or a column of zeros does not disturb what is beside it. In the cell between a node with density and one
without, the density goes to zero as ``3 u^2 - 2 u^3``. Where the true density ends inside that cell this is a guess: for a parabolic
layer up to 1.9 % of the peak with 5 km levels, 3.8 % with 10 km.

Edges
-----
Below the lowest level there is free space. The density is taken down to zero over one grid step under that level, with a continuous
gradient, so that a solver does not meet a jump, and it is nowhere larger than on the level itself. For this the density may not fall
upward at the lowest level (of the grid, or of the density in a column with zeros below): if it does, its vertical slope there is set to
zero. What is given up is accuracy in the first cell, up to 15 % of the change of the logarithm across it. Start the grid where the
density rises with height, or below it.

Above the top level, beside the grid, and before its first or after its last time, nothing is known and the state is NaN. Beside the grid
and out of its times this holds at every height, also on the ground: free space below the lowest level belongs to the columns of the grid.
For rays this means:

- a transmitter beside the grid, or a time outside its times, is refused with a `GridError`. The ray is not followed through the
  unknown part until it flies into the grid;
- a ray that crosses a side of the grid ends there with ``LEFT_GRID``, also under the lowest level, even if it would come back or land
  further on.

So the grid must cover the transmitter, the receiver and all of the path between them. A place up to 2e-5 degrees (2 m) beside the grid
counts as on its edge, and so does a time up to 1 ms outside, because coordinates are often rounded to single precision. A grid that goes
round the Earth has no side in longitude, and one without times holds at any time. A place that does not exist (NaN, or a latitude beyond
90) is NaN at every height.

Collision rates and the magnetic field on the grid are interpolated linearly (the rates in the logarithm).
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ..constants import RE_KM
from ..contracts import FloatArray, MediumState, ThinLayer
from ..errors import ConfigError, GridError
from ..parameters import ParameterSet, default_parameters
from ..tools.geo import east_north, unit_vector
from ..tools.interp import HermiteTable, KnownShare, LinearTable, time_bracket

_POLE_DEG = 90.0 - 1.0e-7  # east is not defined at a pole: points closer than 1 cm are moved here
_NU_FLOOR_HZ = 1.0e-6  # a zero rate, in the logarithm
_KEPT_TIMES = 4
# Outside by no more than this is rounding, and counts as on the edge: single precision has steps of 3e-5 degrees near 360
_EDGE_DEG, _EDGE_KM, _EDGE_S = 2.0e-5, 2.0e-3, 1.0e-3
_CIRCLE_EDGE_DEG = 1.0e-9  # where a circle of longitudes closes


@runtime_checkable
class FieldModel(Protocol):
    """Anything that gives the magnetic field at points, such as `skymamba.ionosphere.magnetic_field.DipoleField`."""

    def vector_t(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike) -> FloatArray:
        """Field in tesla, ``S + (3,)`` (east, north, up)."""
        ...


def _checked_axis(name: str, values: npt.ArrayLike) -> FloatArray:
    a = np.array(values, dtype=float)
    if a.ndim != 1 or len(a) < 2:  # noqa: PLR2004
        raise GridError(f"{name} must be one-dimensional with at least two values, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise GridError(f"{name} holds NaN or infinity")
    if not np.all(np.diff(a) > 0.0):
        raise GridError(f"{name} must increase; it does not at index {int(np.argmin(np.diff(a) > 0.0)) + 1}")
    return a


def _checked_values(name: str, values: npt.ArrayLike, shape: tuple[int, ...], what: str) -> FloatArray:
    a = np.asarray(values, dtype=float)
    if name != "ne_m3":  # collision rate and field may be given for the heights only, or as one value
        with contextlib.suppress(ValueError):
            a = np.broadcast_to(a, shape)
    if a.shape != shape:
        raise GridError(f"{name} has shape {a.shape}, expected {shape} ({what})")
    if not np.all(np.isfinite(a)):
        raise GridError(f"{name} holds {int(np.sum(~np.isfinite(a)))} NaN or infinite values")
    if not name.startswith("b_") and np.any(a < 0.0):
        raise GridError(f"{name} is negative at {int(np.sum(a < 0.0))} points (lowest {a.min():.3g})")
    return a


def _on_axis(values: FloatArray, axis: FloatArray, margin: float) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Values moved into the range of an axis, and which of them are inside or outside by no more than the margin."""
    held = np.clip(values, axis[0], axis[-1])
    return held, np.abs(values - held) <= margin


class _DensityTable:
    """Density and its derivatives at one time: the exponential of a smooth curve, times a weight that is 0 where there is no density.

    The weight goes to zero over one step below the lowest level, and over the cell between a node with density and one without.
    """

    def __init__(self, axes: Sequence[FloatArray], ne_m3: FloatArray, periodic: Sequence[bool], params: ParameterSet) -> None:
        floor = params.number("density_grid.floor_ne_m3")
        ratio = params.number("density_grid.smooth_peak_ratio")
        if floor <= 0.0 or ratio < 1.0:
            raise ConfigError("density_grid.floor_ne_m3 must be positive and density_grid.smooth_peak_ratio at least 1")
        known, change = ne_m3 > floor, float(np.log(ratio))
        log_ne = np.log(np.maximum(ne_m3, floor))
        self._log = HermiteTable(axes, log_ne, periodic=periodic, smooth_change=change, known=known, rises_at_start=True)
        self._bottom, self._step = axes[-1][0], axes[-1][1] - axes[-1][0]
        self._share = None if known.all() else KnownShare(axes, known)
        empty = np.flatnonzero(~known.all(axis=tuple(range(known.ndim - 1))))
        if len(empty):  # heights of the cells that touch a node without density
            self._from, self._to = axes[-1][max(empty[0] - 1, 0)], axes[-1][min(empty[-1] + 1, len(axes[-1]) - 1)]

    def __call__(self, *points: FloatArray) -> tuple[FloatArray, list[FloatArray]]:
        log_ne, *slopes = self._curve(points)
        ne, alt = np.exp(log_ne), points[-1]
        derivatives = [ne * s for s in slopes]
        if self._share is not None:
            near = ((alt >= self._from) & (alt <= self._to)) | (alt < self._bottom)
            if near.any():
                weight, steps = self._share(*(p[near] for p in points))
                for d, s in zip(derivatives, steps, strict=True):
                    d[near] = d[near] * weight + ne[near] * s
                ne[near] *= weight
        under = alt < self._bottom
        if under.any():
            u = np.clip(1.0 + (alt[under] - self._bottom) / self._step, 0.0, 1.0)
            fade = u * u * (3.0 - 2.0 * u)
            for d in derivatives:
                d[under] *= fade
            derivatives[-1][under] += ne[under] * 6.0 * u * (1.0 - u) / self._step
            ne[under] *= fade
        return ne, derivatives

    def _curve(self, points: Sequence[FloatArray]) -> tuple[FloatArray, ...]:
        """Logarithm of the density and its derivatives. Below the lowest level it never rises downward."""
        values = self._log(*points)
        rising = (points[-1] < self._bottom) & (values[-1] < 0.0)  # at the nodes it does not; between them it hardly can
        if rising.any():
            level = [p[rising] for p in points[:-1]]
            for v, held in zip(values, self._log(*level, np.full(int(rising.sum()), self._bottom)), strict=True):
                v[rising] = held
            values[-1][rising] = 0.0
        return values


class _TableMedium:
    """What the gridded media share. ``axes`` are the horizontal axes followed by height; ``ne_m3`` may have time in front."""

    def __init__(
        self,
        axes: Sequence[FloatArray],
        ne_m3: FloatArray,
        *,
        periodic: Sequence[bool],
        time_s: FloatArray | None,
        nu_hz: FloatArray | None,
        b_enu_t: FloatArray | FieldModel | None,
        below: str,
        params: ParameterSet | None,
    ) -> None:
        if below != "free_space":
            raise ConfigError(f"below must be 'free_space', got {below!r}")
        self._axes, self._periodic, self._times = tuple(axes), tuple(periodic), time_s
        self._params = params or default_parameters()
        self._check_units(b_enu_t)
        self._ne = ne_m3
        self._tables: dict[int, _DensityTable] = {}
        self._field = b_enu_t if isinstance(b_enu_t, FieldModel) else None
        self._bottom, self._top = float(axes[-1][0]), float(axes[-1][-1])
        self._free_below = 2.0 * self._bottom - float(axes[-1][1])
        self._nu, self._b = nu_hz, None if self._field is not None else b_enu_t
        self._nu_tables: dict[int, LinearTable] = {}
        self._b_table = None if self._b is None else LinearTable(self._axes, np.asarray(self._b))

    def _check_units(self, b_enu_t: FloatArray | FieldModel | None) -> None:
        """Refuse heights and fields that are too large for their unit."""
        top, highest = float(self._axes[-1][-1]), self._params.number("limits.max_alt_km")
        if top > highest:
            raise GridError(f"alt_km goes up to {top:.6g} km: is it in metres? (limits.max_alt_km is {highest:.6g})")
        if b_enu_t is None or isinstance(b_enu_t, FieldModel):
            return
        size = float(np.max(np.linalg.norm(b_enu_t, axis=-1)))
        if size > self._params.number("limits.max_field_t"):
            raise GridError(f"b_enu_t is up to {size:.3g} T: is it in nT or gauss?")

    def _horizontal(self, lat: FloatArray, lon: FloatArray) -> tuple[list[FloatArray], npt.NDArray[np.bool_]]:
        """Coordinates of points on the horizontal axes, within their limits, and whether the points are inside."""
        raise NotImplementedError

    def _gradient(self, lat: FloatArray, lon: FloatArray, alt: FloatArray, slopes: list[FloatArray]) -> FloatArray:
        """Gradient (east, north, up) from the derivatives along the axes."""
        raise NotImplementedError

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State at the given points, ``time_s`` seconds after the reference time of the grid; NaN beside the grid and outside its times."""
        given = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        shape = given[0].shape
        lat, lon, alt = (v.ravel() for v in given)
        place = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90.0)  # noqa: PLR2004
        if not place.all():
            lat, lon = np.where(place, lat, 0.0), np.where(place, lon, 0.0)
        lat = np.clip(lat, -_POLE_DEG, _POLE_DEG)
        where, inside = self._horizontal(lat, lon)
        inside &= place
        if self._times is not None:
            held, in_time = _on_axis(np.array(time_s, dtype=float), self._times, _EDGE_S)
            inside &= in_time
            time_s = float(held)
        free = inside & (alt <= self._free_below)
        active = inside & (alt > self._free_below) & (alt <= self._top)
        ne, rate, grad = np.zeros(lat.shape), np.zeros(lat.shape), np.zeros((lat.size, 3))
        if active.all():
            ne, slopes, rate = self._density([*where, alt], time_s)
            grad = self._gradient(lat, lon, alt, slopes)
        else:
            if active.any():
                ne[active], slopes, rate[active] = self._density([w[active] for w in (*where, alt)], time_s)
                grad[active] = self._gradient(lat[active], lon[active], alt[active], slopes)
            outside = ~(active | free)
            ne[outside] = rate[outside] = grad[outside] = np.nan
        nu, b = self._companions(lat, lon, np.where(np.isnan(alt), self._bottom, alt), where, time_s)
        for extra in (nu, b):
            if extra is not None:
                extra[np.isnan(ne)] = np.nan
        return MediumState(
            ne_m3=ne.reshape(shape),
            grad_ne_m3_km=grad.reshape(*shape, 3),
            dne_dt_m3_s=rate.reshape(shape),
            nu_hz=None if nu is None else nu.reshape(shape),
            b_t=None if b is None else b.reshape(*shape, 3),
        )

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Height ranges where the levels are closer than ``thin_layers.below_scale_km``, with the spacing as their scale.

        A solver takes short steps there, so use close levels only where they are needed. Ranges whose spacing differs by more than a
        factor of two are kept apart.
        """
        return tuple(_thin_ranges(self._axes[-1], self._params.number("thin_layers.below_scale_km")))

    def _table(self, i: int) -> _DensityTable:
        """Table of the time step ``i``: built when first needed, and only the last few are kept."""
        if i not in self._tables:
            while len(self._tables) >= _KEPT_TIMES:
                del self._tables[next(iter(self._tables))]
            ne = self._ne if self._times is None else self._ne[i]
            self._tables[i] = _DensityTable(self._axes, _closed(ne, self._periodic), self._periodic, self._params)
        return self._tables[i]

    def _density(self, points: list[FloatArray], time_s: float) -> tuple[FloatArray, list[FloatArray], FloatArray]:
        """Density, its derivatives along the axes and its rate. Linear in time, so the rate is constant between two time steps."""
        if self._times is None:
            ne, slopes = self._table(0)(*points)
            return ne, slopes, np.zeros(ne.shape)
        i, w = time_bracket(self._times, time_s)
        (ne0, slopes0), (ne1, slopes1) = self._table(i)(*points), self._table(i + 1)(*points)
        rate = (ne1 - ne0) / (self._times[i + 1] - self._times[i])
        return (1.0 - w) * ne0 + w * ne1, [(1.0 - w) * a + w * b for a, b in zip(slopes0, slopes1, strict=True)], rate

    def _companions(
        self, lat: FloatArray, lon: FloatArray, alt: FloatArray, where: list[FloatArray], time_s: float
    ) -> tuple[FloatArray | None, FloatArray | None]:
        """Collision rate and magnetic field."""
        nu = b = None
        if self._nu is not None:
            if self._times is None:
                nu = self._rate(0, [*where, alt])
            else:
                i, w = time_bracket(self._times, time_s)
                nu = (1.0 - w) * self._rate(i, [*where, alt]) + w * self._rate(i + 1, [*where, alt])
        if self._field is not None:
            b = np.array(self._field.vector_t(lat, lon, alt))
        elif self._b_table is not None:
            b = self._b_table(*where, alt)
        return nu, b

    def _rate(self, i: int, points: list[FloatArray]) -> FloatArray:
        assert self._nu is not None
        if i not in self._nu_tables:
            while len(self._nu_tables) >= _KEPT_TIMES:
                del self._nu_tables[next(iter(self._nu_tables))]
            nu = _closed(self._nu if self._times is None else self._nu[i], self._periodic)
            self._nu_tables[i] = LinearTable(self._axes, np.log(np.maximum(nu, _NU_FLOOR_HZ))[..., None])
        return np.asarray(np.exp(self._nu_tables[i](*points)[:, 0]))


def _thin_ranges(alt: FloatArray, limit_km: float) -> list[ThinLayer]:
    ranges: list[list[float]] = []  # bottom, top, smallest and largest spacing
    for low, high in itertools.pairwise(alt.tolist()):
        step = high - low
        if step >= limit_km * (1.0 - 1e-9):  # rounding of the levels
            continue
        if ranges and ranges[-1][1] == low and max(ranges[-1][3], step) <= 2.001 * min(ranges[-1][2], step):
            ranges[-1] = [ranges[-1][0], high, min(ranges[-1][2], step), max(ranges[-1][3], step)]
        else:
            ranges.append([low - step if low == alt[0] else low, high, step, step])  # with the fade under the lowest level
    return [ThinLayer(bottom, top, step) for bottom, top, step, _ in ranges]


def _closed(values: FloatArray, periodic: Sequence[bool]) -> FloatArray:
    """Repeat the first node of a periodic axis at its end."""
    for k, wraps in enumerate(periodic):
        if wraps:
            values = np.concatenate([values, np.take(values, [0], axis=k)], axis=k)
    return values


class GridMedium(_TableMedium):
    """Density on a grid of latitude, longitude and height, and optionally time (see the module's notes on interpolation and edges).

    Parameters
    ----------
    lat_deg, lon_deg, alt_km
        Axes, increasing, at least two values each. Longitudes may be -180 to 180 or 0 to 360 and may cross either limit
        (``[170, 175, -180, -175]``); a step back by 180 degrees or less is refused as a
        wrong order. A grid that goes round the Earth, with or without the repeated last longitude, is joined.
    ne_m3
        Electron density, ``(lat, lon, alt)`` or ``(time, lat, lon, alt)``. It is not copied: do not change it afterwards.
    nu_hz
        Electron collision frequency, any shape that broadcasts to that of ``ne_m3``, for example ``(alt,)``.
    b_enu_t
        Magnetic field (east, north, up) in tesla: an array that broadcasts to ``(lat, lon, alt, 3)``, for example one vector, or a
        `FieldModel`, which is then evaluated once at the grid points.
    time_s
        Times of the grid, seconds after the reference time. Density is linear in time between them; nothing is known at other times.
        None: the grid holds at every time.
    below
        What is below the lowest level, under the columns of the grid; only ``"free_space"``.

    Notes
    -----
    On a global grid with nodes at a pole, the density there is replaced by its mean over longitude, because it is a single point.
    The gradient is not continuous across a pole.
    """

    def __init__(
        self,
        lat_deg: npt.ArrayLike,
        lon_deg: npt.ArrayLike,
        alt_km: npt.ArrayLike,
        ne_m3: npt.ArrayLike,
        *,
        nu_hz: npt.ArrayLike | None = None,
        b_enu_t: npt.ArrayLike | FieldModel | None = None,
        time_s: npt.ArrayLike | None = None,
        below: str = "free_space",
        params: ParameterSet | None = None,
    ) -> None:
        self.lat_deg, self.alt_km = _checked_axis("lat_deg", lat_deg), _checked_axis("alt_km", alt_km)
        if np.abs(self.lat_deg).max() > 90.0:  # noqa: PLR2004
            raise GridError("lat_deg must be between -90 and 90")
        lon, self.lon_deg = np.array(lon_deg, dtype=float), _unwrapped_longitude(lon_deg)
        repeated = np.isclose(self.lon_deg[-1] - self.lon_deg[0], 360.0, rtol=0.0, atol=1e-6)
        if repeated:
            self.lon_deg = self.lon_deg[:-1]
        self.time_s = None if time_s is None else _checked_axis("time_s", time_s)
        front = () if self.time_s is None else (len(self.time_s),)
        shape = (*front, len(self.lat_deg), len(lon), len(self.alt_km))
        what = "lat, lon, alt" if self.time_s is None else "time, lat, lon, alt"
        ne = _checked_values("ne_m3", ne_m3, shape, what)
        nu = None if nu_hz is None else _checked_values("nu_hz", nu_hz, shape, what)
        if repeated:
            ne, nu = ne[..., :-1, :], None if nu is None else nu[..., :-1, :]
        self._wraps = _goes_round(self.lon_deg)
        if self._wraps:
            ne = self._single_valued_poles(ne)
        axes = [self.lat_deg, np.r_[self.lon_deg, self.lon_deg[0] + 360.0] if self._wraps else self.lon_deg, self.alt_km]
        super().__init__(
            axes,
            ne,
            periodic=(False, self._wraps, False),
            time_s=self.time_s,
            nu_hz=nu,
            b_enu_t=_field_on_grid(b_enu_t, axes, repeated=repeated, wraps=self._wraps),
            below=below,
            params=params,
        )

    def _single_valued_poles(self, ne: FloatArray) -> FloatArray:
        rows = [k for k in (0, -1) if np.isclose(abs(self.lat_deg[k]), 90.0, rtol=0.0, atol=1e-9)]
        if rows:
            ne = np.array(ne)
            for k in rows:
                ne[..., k, :, :] = ne[..., k, :, :].mean(axis=-2, keepdims=True)
        return ne

    def _horizontal(self, lat: FloatArray, lon: FloatArray) -> tuple[list[FloatArray], npt.NDArray[np.bool_]]:
        first, margin = self._axes[1][0], _CIRCLE_EDGE_DEG if self._wraps else _EDGE_DEG
        shifted = first + np.mod(lon - first, 360.0)
        shifted = np.where(shifted - first > 360.0 - margin, first, shifted)  # just west of the first longitude
        lat, in_lat = _on_axis(lat, self.lat_deg, _EDGE_DEG)
        shifted, in_lon = _on_axis(shifted, self._axes[1], margin)
        return [lat, shifted], in_lat & in_lon

    def _gradient(self, lat: FloatArray, lon: FloatArray, alt: FloatArray, slopes: list[FloatArray]) -> FloatArray:
        del lon
        per_km = np.degrees(1.0 / (RE_KM + alt))
        return np.stack([slopes[1] * per_km / np.cos(np.radians(lat)), slopes[0] * per_km, slopes[2]], axis=-1)


def _unwrapped_longitude(lon_deg: npt.ArrayLike) -> FloatArray:
    lon = np.array(lon_deg, dtype=float)
    if lon.ndim == 1 and np.sum(np.diff(lon) < 0.0) == 1:
        turn = int(np.argmin(np.diff(lon))) + 1
        if lon[turn - 1] - lon[turn] > 180.0:  # noqa: PLR2004 (a step over the date line or over 0; a smaller one is a wrong order)
            lon[turn:] += 360.0
    lon = _checked_axis("lon_deg", lon)
    if lon[-1] - lon[0] > 360.0 + 1e-6:
        raise GridError(f"lon_deg covers {lon[-1] - lon[0]:.6g} degrees, more than the circle")
    return lon


def _goes_round(lon: FloatArray) -> bool:
    """True when the gap that is left is no larger than a grid step."""
    return bool(lon[0] + 360.0 - lon[-1] <= 1.001 * float(np.max(np.diff(lon))) and lon[-1] - lon[0] > 180.0)  # noqa: PLR2004


def _field_on_grid(
    b: npt.ArrayLike | FieldModel | None, axes: list[FloatArray], *, repeated: bool, wraps: bool
) -> FloatArray | None:
    """Field at the nodes, including the longitude that closes the circle."""
    if b is None:
        return None
    n_lat, n_lon, n_alt = (len(a) for a in axes)
    if isinstance(b, FieldModel):
        lat, lon, alt = np.meshgrid(np.clip(axes[0], -_POLE_DEG, _POLE_DEG), axes[1], axes[2], indexing="ij")
        return b.vector_t(lat, lon, alt)
    given = n_lon - 1 + repeated if wraps else n_lon
    field = _checked_values("b_enu_t", b, (n_lat, given, n_alt, 3), "lat, lon, alt, 3")
    return _closed(field[:, : n_lon - 1], (False, True)) if wraps else field


class ProfileMedium(_TableMedium):
    """Density that depends on height only, given at levels: the same everywhere on the Earth and at every time.

    Parameters are those of `GridMedium`; ``nu_hz`` broadcasts to ``(alt,)`` and ``b_enu_t`` is one vector, ``(alt, 3)``, or a
    `FieldModel`, which is then evaluated at every point asked for.
    """

    def __init__(
        self,
        alt_km: npt.ArrayLike,
        ne_m3: npt.ArrayLike,
        *,
        nu_hz: npt.ArrayLike | None = None,
        b_enu_t: npt.ArrayLike | FieldModel | None = None,
        below: str = "free_space",
        params: ParameterSet | None = None,
    ) -> None:
        self.alt_km = _checked_axis("alt_km", alt_km)
        shape = self.alt_km.shape
        super().__init__(
            [self.alt_km],
            _checked_values("ne_m3", ne_m3, shape, "alt"),
            periodic=(False,),
            time_s=None,
            nu_hz=None if nu_hz is None else _checked_values("nu_hz", nu_hz, shape, "alt"),
            b_enu_t=_plain_field(b_enu_t, shape, "alt, 3"),
            below=below,
            params=params,
        )

    def _horizontal(self, lat: FloatArray, lon: FloatArray) -> tuple[list[FloatArray], npt.NDArray[np.bool_]]:
        del lon
        return [], np.ones(lat.shape, dtype=bool)

    def _gradient(self, lat: FloatArray, lon: FloatArray, alt: FloatArray, slopes: list[FloatArray]) -> FloatArray:
        del lon, alt
        zero = np.zeros(lat.shape)
        return np.stack([zero, zero, slopes[0]], axis=-1)


def _plain_field(b: npt.ArrayLike | FieldModel | None, shape: tuple[int, ...], what: str) -> FloatArray | FieldModel | None:
    return b if b is None or isinstance(b, FieldModel) else _checked_values("b_enu_t", b, (*shape, 3), what)


class SliceMedium(_TableMedium):
    """Density in the vertical plane of a great circle, the same at every distance to the side of it.

    Parameters
    ----------
    lat_deg, lon_deg, azimuth_deg
        Point where ``range_km`` is zero, and direction of the great circle there (clockwise from north).
    range_km
        Distances along the ground, increasing; may start below zero. Beyond both ends the state is NaN at every height, as beside a
        `GridMedium`: the range must hold the whole path of a ray.
    alt_km, ne_m3
        Levels, and density ``(range, alt)``.
    nu_hz, b_enu_t, below
        As in `ProfileMedium`, with shapes ``(range, alt)`` and ``(range, alt, 3)``. The field stays (east, north, up), not along the path.
    """

    def __init__(
        self,
        lat_deg: float,
        lon_deg: float,
        azimuth_deg: float,
        range_km: npt.ArrayLike,
        alt_km: npt.ArrayLike,
        ne_m3: npt.ArrayLike,
        *,
        nu_hz: npt.ArrayLike | None = None,
        b_enu_t: npt.ArrayLike | FieldModel | None = None,
        below: str = "free_space",
        params: ParameterSet | None = None,
    ) -> None:
        self.range_km, self.alt_km = _checked_axis("range_km", range_km), _checked_axis("alt_km", alt_km)
        if not (abs(lat_deg) <= 90.0 and np.isfinite(lon_deg) and np.isfinite(azimuth_deg)):  # noqa: PLR2004
            raise GridError(f"lat_deg must be between -90 and 90 and the rest finite, got {lat_deg}, {lon_deg}, {azimuth_deg}")
        east, north = east_north(lat_deg, lon_deg)
        azimuth = np.radians(azimuth_deg)
        self._start, self._ahead = unit_vector(lat_deg, lon_deg), np.sin(azimuth) * east + np.cos(azimuth) * north
        shape = (len(self.range_km), len(self.alt_km))
        super().__init__(
            [self.range_km, self.alt_km],
            _checked_values("ne_m3", ne_m3, shape, "range, alt"),
            periodic=(False, False),
            time_s=None,
            nu_hz=None if nu_hz is None else _checked_values("nu_hz", nu_hz, shape, "range, alt"),
            b_enu_t=_plain_field(b_enu_t, shape, "range, alt, 3"),
            below=below,
            params=params,
        )

    def _horizontal(self, lat: FloatArray, lon: FloatArray) -> tuple[list[FloatArray], npt.NDArray[np.bool_]]:
        p = unit_vector(lat, lon)
        along = RE_KM * np.arctan2(p @ self._ahead, p @ self._start)
        along, inside = _on_axis(along, self.range_km, _EDGE_KM)
        return [along], inside

    def _gradient(self, lat: FloatArray, lon: FloatArray, alt: FloatArray, slopes: list[FloatArray]) -> FloatArray:
        p = unit_vector(lat, lon)
        x, y = p @ self._start, p @ self._ahead
        beside = np.hypot(x, y)  # cosine of the angular distance to the great circle
        forward = (x[:, None] * self._ahead - y[:, None] * self._start) / beside[:, None]
        size = slopes[0] * RE_KM / ((RE_KM + alt) * beside)
        east, north = east_north(lat, lon)
        return np.stack([size * np.sum(forward * east, -1), size * np.sum(forward * north, -1), slopes[1]], axis=-1)


__all__ = ["FieldModel", "GridMedium", "ProfileMedium", "SliceMedium"]
