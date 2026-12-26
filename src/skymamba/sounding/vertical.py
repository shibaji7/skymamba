# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
r"""Vertical ionogram with a sporadic-E layer that lets part of the wave through.

`skymamba.raytrace.vertical` follows a wave up to where its index is zero. A thin layer does not work like that: it reflects a part of the
wave, also a little above its critical frequency, and lets the rest through, also a little below. Two traces are then seen at one
frequency. Here the density above the site is taken apart:

- **The background** is the medium with the thin layer cut out: the density is a straight line between the edges of the layer. Its echoes,
  from the E or the F layer, come from `skymamba.raytrace.vertical`, and their absorption, up and down, from `skymamba.absorption`.
- **The thin layer** in its surroundings is solved as a full wave (`skymamba.fullwave.layers1d`), from below the ionosphere to just above
  the layer. With amplitudes R of the echo and T of the wave that goes through,

  - the echo of the layer has the loss :math:`-20 \log_{10}|R|` and the virtual height that follows from the phase of R,
    :math:`h' = z_0 - \frac{c}{4\pi} \frac{d \arg R}{df}`, with :math:`z_0` the height where the solution starts;
  - an echo from above passes the layer twice: its loss grows by :math:`-40 \log_{10}|T/T_b|` and its virtual height by the difference
    of :math:`-\frac{c}{2\pi} \frac{d \arg T}{df}` with and without the layer, where :math:`T_b` is the background alone.

**Modes.** For O and X the wave below the layer has the polarisation of the mode in thin plasma, and only the part of the result with the
same polarisation is counted. What the layer turns into the other mode is lost here.

**Which echoes there are.** If the background turns the wave below the thin layer, there is only that echo. If it turns it inside the thin
layer, there is only the echo of the thin layer. Otherwise there are two. Several thin layers above one site are treated as one, and named
Es.

**Losses.** ``layer_loss_db`` is what the thin layer does: weak reflection or two passes, with the collisions inside it.
``absorption_db`` is the absorption in the background, two way. ``loss_db`` is their sum, and for several hops the losses of all of them
with ``vertical_sounding.ground_loss_db`` for each reflection from the ground. Spreading and focusing are not in it. A medium without
collision rates gives NaN in ``absorption_db``, and ``loss_db`` is then without absorption.

**Left out:** echoes that go to and fro between the F layer and the top of the thin layer, patches and tilts of the layer (its density
above the site is used), and scatter from irregularities in it, which makes real sporadic E look more transparent than a smooth layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from ..absorption import vertical_absorption
from ..constants import C_KM_S
from ..contracts import ComplexArray, FloatArray, Medium, MediumState, Mode, RayStatus, ThinLayer, thin_layers
from ..errors import InputError
from ..fullwave.layers1d import VerticalProfile, reflection_transmission, reflection_transmission_magnetised, vertical_profile
from ..parameters import ParameterSet, default_parameters
from ..physics.appleton_hartree import polarisation
from ..raytrace.vertical import Ionogram, ionogram
from ..units import plasma_frequency_hz
from ._common import positive, require_known, warn_once
from ._fan import checked_frequency, checked_place
from ._layers import Layer, layers_of, peaks_above
from .table import Table, make_table

_UNITS = {
    "freq_hz": "Hz",
    "mode": "",
    "layer": "",
    "hops": "1",
    "virtual_height_km": "km",
    "reflection_height_km": "km",
    "layer_loss_db": "dB",
    "absorption_db": "dB",
    "loss_db": "dB",
}


@dataclass(frozen=True)
class Slab:
    """Heights that a thin layer takes above the site."""

    bottom_km: float
    peak_km: float
    top_km: float


@dataclass(frozen=True)
class WithoutLayer:
    """A medium with a range of heights cut out: the density there is a straight line between the densities at the two edges."""

    medium: Medium
    slab: Slab

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """Those of the medium."""
        return thin_layers(self.medium)

    def state(self, lat_deg: npt.ArrayLike, lon_deg: npt.ArrayLike, alt_km: npt.ArrayLike, time_s: float = 0.0) -> MediumState:
        """State of the medium, with the straight line inside the range."""
        m = self.medium.state(lat_deg, lon_deg, alt_km, time_s)
        lat, lon, alt = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        inside = (alt > self.slab.bottom_km) & (alt < self.slab.top_km)
        if not inside.any():
            return m
        low, high = (self.medium.state(lat, lon, np.full(alt.shape, h), time_s) for h in (self.slab.bottom_km, self.slab.top_km))
        width = self.slab.top_km - self.slab.bottom_km
        part = (alt - self.slab.bottom_km) / width
        grad = (1.0 - part[..., None]) * low.grad_ne_m3_km + part[..., None] * high.grad_ne_m3_km
        grad[..., 2] = (high.ne_m3 - low.ne_m3) / width
        return replace(
            m,
            ne_m3=np.where(inside, (1.0 - part) * low.ne_m3 + part * high.ne_m3, m.ne_m3),
            grad_ne_m3_km=np.where(inside[..., None], grad, m.grad_ne_m3_km),
            dne_dt_m3_s=np.where(inside, (1.0 - part) * low.dne_dt_m3_s + part * high.dne_dt_m3_s, m.dne_dt_m3_s),
        )


class _Site(NamedTuple):
    medium: Medium
    lat_deg: float
    lon_deg: float
    time_s: float
    params: ParameterSet

    def number(self, name: str) -> float:
        return positive(self.params, f"vertical_sounding.{name}")

    def place(self) -> dict[str, float]:
        return {"lat_deg": self.lat_deg, "lon_deg": self.lon_deg, "time_s": self.time_s}


def _slab(site: _Site) -> Slab | None:
    """Range of the thin layers above the site, None if there is none."""
    peaks = peaks_above(site.medium, site.lat_deg, site.lon_deg, site.time_s, site.params, step_km=site.number("scan_step_km"))
    thin = [p for p in peaks if p.layer is Layer.ES]
    if not thin:
        return None
    strongest = max(thin, key=lambda p: float(site.medium.state(site.lat_deg, site.lon_deg, p.alt_km, site.time_s).ne_m3))
    return Slab(min(p.bottom_km for p in thin), strongest.alt_km, max(p.top_km for p in thin))


class _Amplitudes(NamedTuple):
    """Echo and transmitted wave of one mode, for a few frequencies."""

    reflected: ComplexArray
    transmitted: ComplexArray


class _FullWave:
    """Full-wave solution from below the ionosphere to just above the thin layer, with and without this layer."""

    def __init__(self, site: _Site, slab: Slab) -> None:
        self.site, self.slab = site, slab
        self.params = site.params.with_overrides({"layers1d.step_tolerance": site.number("step_tolerance")})
        self.step_hz = site.number("delay_step_hz")
        self.known: dict[tuple[float, bool, bool], tuple[ComplexArray, ComplexArray]] = {}
        below = np.arange(0.0, slab.bottom_km, site.number("background_step_km"))
        across = np.linspace(slab.bottom_km, slab.top_km, int(site.number("layer_steps")) + 1)
        self.z_km = np.concatenate([below, across, [slab.top_km + site.number("fade_km")]])
        self.layered = self._profile(site.medium)
        self.background = self._profile(WithoutLayer(site.medium, slab))

    def _profile(self, medium: Medium) -> VerticalProfile:
        s = self.site
        p = vertical_profile(medium, 1e3 * self.z_km, lat_deg=s.lat_deg, lon_deg=s.lon_deg, time_s=s.time_s)
        ne = p.ne_m3.copy()
        ne[-1] = 0.0
        return replace(p, ne_m3=ne)

    def start(self, freq_hz: float) -> int:
        """Last height below which the plasma does not matter at this frequency."""
        x = (plasma_frequency_hz(self.layered.ne_m3) / freq_hz) ** 2
        return max(int(np.argmax(x > self.site.number("start_x"))) - 1, 0)

    def _solve(self, freq_hz: float, *, layered: bool, magnetised: bool) -> tuple[ComplexArray, ComplexArray]:
        """Amplitudes at the frequency and a step below and above it; matrices with a field. Kept for the other mode."""
        key = freq_hz, layered, magnetised
        if key not in self.known:
            p, i = self.layered if layered else self.background, self.start(freq_hz)
            f = freq_hz + self.step_hz * np.array([-1.0, 1.0])
            nu = None if p.nu_hz is None else p.nu_hz[i:]
            z, ne, q = p.z_m[i:], p.ne_m3[i:], self.params
            if magnetised:
                assert p.b_enu_t is not None
                b = p.b_enu_t[i:]
                full = reflection_transmission_magnetised(
                    z, ne, f, incidence_deg=0.0, nu_hz=nu, b_enu_t=b, azimuth_deg=0.0, params=q
                )
                self.known[key] = full.reflection, full.transmission
            else:
                plain = reflection_transmission(z, ne, f, incidence_deg=0.0, nu_hz=nu, params=q)
                self.known[key] = plain.reflection, plain.transmission
        return self.known[key]

    def of(self, freq_hz: float, mode: Mode, *, layered: bool) -> _Amplitudes:
        """Amplitudes of one mode a step below and above the frequency."""
        r, t = self._solve(freq_hz, layered=layered, magnetised=mode is not Mode.ISOTROPIC)
        if mode is Mode.ISOTROPIC:
            return _Amplitudes(r, t)
        assert self.layered.b_enu_t is not None
        e, back = _mode_axes(freq_hz, mode, self.layered.b_enu_t[self.start(freq_hz)])
        # Parallel amplitudes are Z0 H_y: the northward field has the sign of the vertical direction of travel
        up, pick = e[[1, 0]], back[[1, 0]]
        return _Amplitudes(np.einsum("i,fij,j->f", pick * [1.0, -1.0], r, up), np.einsum("i,fij,j->f", pick, t, up))


def _mode_axes(freq_hz: float, mode: Mode, b_enu_t: FloatArray) -> tuple[ComplexArray, ComplexArray]:
    """Electric field (north, west) of a vertical wave of the mode in thin plasma, and the row that picks this mode from any field.

    The two modes do not depend on whether the wave goes up or down, if the field is written in axes fixed to the ground.
    """
    level = float(np.hypot(b_enu_t[0], b_enu_t[1]))
    strength = float(np.hypot(level, b_enu_t[2]))
    if strength == 0:
        raise InputError(f"mode {mode} needs a magnetic field, and it is zero above the site")
    # axis 1 of `polarisation` points away from the horizontal part of the field, axis 2 is up x axis 1
    away = -np.array([b_enu_t[1], -b_enu_t[0]]) / level if level > 0 else np.array([1.0, 0.0])
    aside = np.array([-away[1], away[0]])
    theta = float(np.degrees(np.arctan2(level, b_enu_t[2])))
    both = []
    for m in (Mode.O, Mode.X):
        rho = complex(polarisation(freq_hz, 0.0, mode=m, b_t=strength, theta_deg=theta))
        field = away + rho * aside if np.isfinite(rho) else aside.astype(np.complex128)
        both.append(field / np.linalg.norm(field))
    picks = np.linalg.inv(np.stack(both, axis=1))
    k = 0 if mode is Mode.O else 1
    return both[k], picks[k]


def _db(power_ratio: FloatArray | float) -> float:
    with np.errstate(divide="ignore"):
        return float(-10.0 * np.log10(power_ratio))


def _delay_km(amplitudes: ComplexArray, step_hz: float) -> float:
    """Group path that belongs to a pair of amplitudes a step below and above the frequency."""
    return float(-C_KM_S / (2.0 * np.pi) * np.angle(amplitudes[1] / amplitudes[0]) / (2.0 * step_hz))


def _power(amplitudes: ComplexArray) -> float:
    """Geometric mean of the powers on both sides of the frequency."""
    return float(np.prod(np.abs(amplitudes)))


class _Echo(NamedTuple):
    layer: Layer
    virtual_km: float
    height_km: float
    layer_loss_db: float
    absorption_db: float


class _Sounder:
    """The site, its thin layer and what was calculated for it."""

    def __init__(self, site: _Site) -> None:
        self.site, self.slab = site, _slab(site)
        self.wave = None if self.slab is None else _FullWave(site, self.slab)
        self.background: Medium = site.medium if self.slab is None else WithoutLayer(site.medium, self.slab)
        at_ground = site.medium.state(site.lat_deg, site.lon_deg, 0.0, site.time_s)
        self.has_collisions = at_ground.nu_hz is not None

    def gram(self, medium: Medium, freqs_hz: FloatArray, mode: Mode) -> Ionogram:
        return ionogram(medium, freqs_hz, modes=[mode], **self.site.place(), params=self.site.params)

    def absorption_db(self, freqs_hz: FloatArray, mode: Mode, top_km: float | None) -> FloatArray:
        """Two-way absorption in the background, up to the reflection or up to a height."""
        if not self.has_collisions:
            return np.full(freqs_hz.shape, np.nan)
        s = self.site
        return vertical_absorption(
            self.background,
            freqs_hz,
            lat_deg=s.lat_deg,
            lon_deg=s.lon_deg,
            mode=mode,
            top_km=top_km,
            two_way=True,
            time_s=s.time_s,
            params=s.params,
        ).total_db

    def through_db(self, freq_hz: float, mode: Mode) -> tuple[float, float]:
        """Loss of an echo from above on its two passes through the thin layer, and what they add to its virtual height."""
        assert self.wave is not None
        with_layer, without = (self.wave.of(freq_hz, mode, layered=v).transmitted for v in (True, False))
        loss = 2.0 * _db(_power(with_layer) / _power(without))
        return loss, _delay_km(with_layer, self.wave.step_hz) - _delay_km(without, self.wave.step_hz)

    def echoes(self, freqs_hz: FloatArray, mode: Mode) -> list[list[_Echo]]:
        """Echoes of each frequency from the ground up."""
        s, base = self.site, self.gram(self.background, freqs_hz, mode)
        height, virtual = base.reflection_height_km[0], base.virtual_height_km[0]
        echo = np.isfinite(height)
        name = np.full(freqs_hz.shape, None, dtype=object)
        where = np.full(int(echo.sum()), s.lat_deg), np.full(int(echo.sum()), s.lon_deg)
        name[echo] = layers_of(self.background, *where, height[echo], s.time_s, s.params)
        lost = np.full(freqs_hz.shape, np.nan)
        if echo.any():
            lost[echo] = self.absorption_db(freqs_hz[echo], mode, None)
        out: list[list[_Echo]] = [[] for _ in range(freqs_hz.size)]
        if self.slab is None:
            for i in np.flatnonzero(echo):
                out[i] = [_Echo(name[i], float(virtual[i]), float(height[i]), 0.0, float(lost[i]))]
            return out
        turned = self.gram(s.medium, freqs_hz, mode).reflection_height_km[0]
        reached = np.isin(base.status[0], [RayStatus.REFLECTED, RayStatus.PENETRATED]) & ~(height < self.slab.bottom_km)
        below = np.full(freqs_hz.shape, np.nan)
        if reached.any():
            below[reached] = self.absorption_db(freqs_hz[reached], mode, self.slab.bottom_km)
        for i in np.flatnonzero(reached | echo):
            upper = _Echo(name[i], float(virtual[i]), float(height[i]), 0.0, float(lost[i])) if echo[i] else None
            if not reached[i]:
                assert upper is not None
                out[i] = [upper]
                continue
            f = float(freqs_hz[i])
            inside = self.slab.bottom_km <= turned[i] <= self.slab.top_km
            out[i] = [self._thin_echo(f, mode, float(turned[i]) if inside else self.slab.peak_km, float(below[i]))]
            if upper is not None and height[i] > self.slab.top_km:
                loss, delay = self.through_db(f, mode)
                out[i].append(upper._replace(virtual_km=upper.virtual_km + delay, layer_loss_db=loss))
        return out

    def _thin_echo(self, freq_hz: float, mode: Mode, height_km: float, below_db: float) -> _Echo:
        """Echo of the thin layer; ``below_db`` is the two-way absorption under it."""
        assert self.wave is not None and self.slab is not None
        r = self.wave.of(freq_hz, mode, layered=True).reflected
        start = float(self.wave.z_km[self.wave.start(freq_hz)])
        loss = _db(_power(r))
        if self.has_collisions:
            loss += float(self.absorption_db(np.array([freq_hz]), mode, start)[0]) - below_db if start > 0 else -below_db
        return _Echo(Layer.ES, start + 0.5 * _delay_km(r, self.wave.step_hz), height_km, loss, below_db)


def _modes(modes: Sequence[Mode | str]) -> list[Mode]:
    out = [Mode(m) for m in modes]
    if not out:
        raise InputError("modes is empty")
    return out


def _site(medium: Medium, lat_deg: float, lon_deg: float, time_s: float, params: ParameterSet | None) -> _Site:
    checked_place(lat_deg, lon_deg)
    if not isinstance(medium, Medium):
        raise InputError(f"medium must be a Medium, got {type(medium).__name__}")
    require_known(medium, float(lat_deg), float(lon_deg), float(time_s), "site")
    return _Site(medium, float(lat_deg), float(lon_deg), float(time_s), default_parameters() if params is None else params)


def vertical_ionogram(
    medium: Medium,
    freqs_hz: npt.ArrayLike,
    *,
    lat_deg: float,
    lon_deg: float,
    modes: Sequence[Mode | str] = (Mode.O, Mode.X),
    hops: int = 1,
    max_layer_loss_db: float | None = None,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> Table:
    """Find every echo above a site, with sporadic E, what is seen through it, and their losses.

    Parameters
    ----------
    medium
        The ionosphere; with ``b_t`` for the modes O and X, and with ``nu_hz`` for absorption.
    freqs_hz
        Sounding frequencies.
    lat_deg, lon_deg, time_s
        Site of the sounder, and the time given to the medium.
    modes
        Any of ``"O"``, ``"X"`` and ``"isotropic"``.
    hops
        Largest number of hops: each echo is repeated at 2, 3, ... times its virtual height.
    max_layer_loss_db
        Leave out echoes with more ``layer_loss_db`` in one hop (None: ``vertical_sounding.max_layer_loss_db``).
    params
        Settings (None: the shipped ones).

    Returns
    -------
    Table
        One row for each echo, in the order of the modes, the frequencies, the hops and the height. No row where there is no echo. ``layer``
        is ``E``, ``Es`` or ``F``. ``reflection_height_km`` of Es is the height where the index is zero, or the peak of the layer above its
        critical frequency.

    Raises
    ------
    GridError
        If the site or the time is outside a gridded medium.

    Notes
    -----
    Each frequency takes four full-wave solutions if there is a thin layer, about half a second in all.
    """
    site = _site(medium, lat_deg, lon_deg, time_s, params)
    f = np.array([checked_frequency(v) for v in np.atleast_1d(np.asarray(freqs_hz, dtype=float)).ravel().tolist()])
    if isinstance(hops, bool) or not isinstance(hops, int) or hops < 1:
        raise InputError(f"hops must be a whole number of at least 1, got {hops!r}")
    most = site.number("max_layer_loss_db") if max_layer_loss_db is None else float(max_layer_loss_db)
    ground = positive(site.params, "vertical_sounding.ground_loss_db")
    rows = []
    kinds = _modes(modes)
    with warn_once():
        sounder = _Sounder(site)
        for mode in kinds:
            for freq, found in zip(f.tolist(), sounder.echoes(f, mode) if f.size else [], strict=True):
                seen = [e for e in found if not e.layer_loss_db > most]
                for n in range(1, hops + 1):
                    for e in seen:
                        thin, absorbed = n * e.layer_loss_db, n * e.absorption_db
                        total = thin + (absorbed if sounder.has_collisions else 0.0) + (n - 1) * ground
                        rows.append((freq, mode.value, str(e.layer), n, n * e.virtual_km, e.height_km, thin, absorbed, total))
    slab = sounder.slab
    meta = {
        **site.place(),
        "modes": [m.value for m in kinds],
        "hops": hops,
        "max_layer_loss_db": most,
        "absorption": sounder.has_collisions,
        "thin_layer_km": None if slab is None else [slab.bottom_km, slab.peak_km, slab.top_km],
        "parameters": site.params.fingerprint(),
    }
    return make_table("vertical ionogram", _UNITS, rows, meta)


def blanketing_frequency_hz(
    medium: Medium,
    *,
    lat_deg: float,
    lon_deg: float,
    mode: Mode | str = Mode.O,
    loss_db: float | None = None,
    time_s: float = 0.0,
    params: ParameterSet | None = None,
) -> float:
    """Lowest frequency at which a wave from above gets through the sporadic-E layer, down and up, with less than a given loss.

    The background may let nothing through at this frequency: the number describes the thin layer. NaN if there is no thin layer.
    Arguments as in `vertical_ionogram`, and

    Parameters
    ----------
    loss_db
        Largest loss on the two passes (None: ``vertical_sounding.blanketing_loss_db``).
    """
    site = _site(medium, lat_deg, lon_deg, time_s, params)
    limit = site.number("blanketing_loss_db") if loss_db is None else float(loss_db)
    if not (np.isfinite(limit) and limit > 0):
        raise InputError(f"loss_db must be positive, got {loss_db}")
    m = Mode(mode)
    sounder = _Sounder(site)
    if sounder.slab is None:
        return np.nan
    peak = float(medium.state(site.lat_deg, site.lon_deg, sounder.slab.peak_km, site.time_s).ne_m3)
    hi = float(plasma_frequency_hz(peak))
    lo = hi
    while sounder.through_db(hi, m)[0] > limit:
        lo, hi = hi, hi * 1.2
    while lo == hi or sounder.through_db(lo, m)[0] <= limit:
        hi, lo = lo, lo / 1.2
    return float(brentq(lambda f: sounder.through_db(f, m)[0] - limit, lo, hi, rtol=1e-6))


__all__ = ["blanketing_frequency_hz", "vertical_ionogram"]
