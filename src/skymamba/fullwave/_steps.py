# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Maxwell's equations in a layered medium as a first-order system, solved step by step to a set accuracy.

Fields go as exp(i omega t - i k0 S x), S = sin(incidence), and h = Z0 H. With the state (Ex, Ey, hx, hy),

    Ex' = -i k0 (hy + S Ez),  Ey' = i k0 hx,  hx' = i k0 (Dy - S^2 Ey),  hy' = -i k0 Dx,

where D = eps E and Ez follows from Dz = -S hy (the system of Clemmow and Heading 1954 and Berreman 1972, derived here from Maxwell's
equations). It is rewritten for the amplitudes of the free-space waves going up and down.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import C_M_S, ME_KG, QE_C
from ..contracts import ComplexArray, FloatArray
from ..errors import ConvergenceError, InputError
from ._plasma import isotropic_permittivity, permittivity
from ._profile import Profile
from ._scattering import MAX_NORM, Scattering, exponential, from_transfer, join

IntArray = npt.NDArray[np.intp]
Matrix = Callable[[IntArray, FloatArray], ComplexArray]
"""System matrix at a fraction (0 to 1) of the way through given segments of the profile."""
_IMPEDANCES = tuple(10.0 ** (0.25 * k) for k in range(-6, 9))
_MAX_HALVINGS = 45  # a fraction of a segment keeps 1e-14 of it; reached only at a singular point


@dataclass(frozen=True)
class Wave:
    """Frequency and direction of the incident wave."""

    freq_hz: float
    k0: float
    s: float
    c: float

    @classmethod
    def at(cls, freq_hz: float, incidence_deg: float) -> Wave:
        """Wave at an angle from the vertical."""
        a = np.radians(incidence_deg)
        return cls(freq_hz, 2.0 * np.pi * freq_hz / C_M_S, float(np.sin(a)), float(np.cos(a)))


def _between(v: FloatArray, seg: IntArray, frac: FloatArray) -> FloatArray:
    f = frac if v.ndim == 1 else frac[:, None]
    return np.asarray(v[seg] * (1.0 - f) + v[seg + 1] * f)


def wave_basis(c: float, *, magnetised: bool, parallel: bool = False) -> FloatArray:
    """Columns: state of the free-space waves (up, then down) of unit amplitude, perpendicular then parallel.

    A perpendicular wave has Ey = 1; a parallel wave has hy = 1, so that its Ex is +c going up and -c going down.
    """
    if not magnetised:
        return np.array([[c, -c], [1.0, 1.0]]) if parallel else np.array([[1.0, 1.0], [-c, c]])
    return np.array([[0.0, c, 0.0, -c], [1.0, 0.0, 1.0, 0.0], [-c, 0.0, c, 0.0], [0.0, 1.0, 0.0, 1.0]])


def vertical_field_row(eps: ComplexArray, s: float) -> ComplexArray:
    """Row that gives Ez from the state (Ex, Ey, hx, hy)."""
    row = np.zeros((*eps.shape[:-2], 4), dtype=np.complex128)
    row[..., 0], row[..., 1], row[..., 3] = eps[..., 2, 0], eps[..., 2, 1], s
    needed = (row != 0).any(axis=-1)
    row[needed] /= -eps[needed][:, 2, 2, None]
    return row


def _isotropic_state(eps: ComplexArray, s: float, *, parallel: bool) -> ComplexArray:
    m = np.zeros((eps.size, 2, 2), dtype=np.complex128)
    if parallel:
        m[:, 0, 1] = 1.0 if s == 0 else 1.0 - s * s / eps
        m[:, 1, 0] = eps
    else:
        m[:, 0, 1], m[:, 1, 0] = -1.0, s * s - eps
    return m


def _magnetised_state(eps: ComplexArray, s: float) -> ComplexArray:
    ez = vertical_field_row(eps, s)
    m = np.zeros((eps.shape[0], 4, 4), dtype=np.complex128)
    m[:, 0] = s * ez
    m[:, 0, 3] += 1.0
    m[:, 1, 2] = -1.0
    for row, d, sign in ((2, 1, -1.0), (3, 0, 1.0)):
        m[:, row] = sign * eps[:, d, 2, None] * ez
        m[:, row, :2] += sign * eps[:, d, :2]
    m[:, 2, 1] += s * s
    return m


def state_system(p: Profile, wave: Wave, *, parallel: bool = False) -> Matrix:
    """System matrix for the state: 4 x 4 with a magnetic field, 2 x 2 for one polarisation without."""
    check_resonance(p, wave, parallel=parallel)

    def at(seg: IntArray, frac: FloatArray) -> ComplexArray:
        ne, nu = _between(p.ne_m3, seg, frac), _between(p.nu_hz, seg, frac)
        if p.b_xyz_t is None:
            state = _isotropic_state(isotropic_permittivity(wave.freq_hz, ne, nu), wave.s, parallel=parallel)
        else:
            state = _magnetised_state(permittivity(wave.freq_hz, ne, nu, _between(p.b_xyz_t, seg, frac)), wave.s)
        return np.asarray(-1j * wave.k0 * state)

    return at


def _gyroresonance(p: Profile, freq_hz: float, free: npt.NDArray[np.bool_]) -> float | None:
    """Top of the first segment with electrons but no collisions in which the gyrofrequency equals the wave frequency."""
    assert p.b_xyz_t is not None
    y = QE_C * p.b_xyz_t / (2.0 * np.pi * freq_hz * ME_KG)
    low, step = y[:-1], np.diff(y, axis=0)
    square = np.sum(step * step, axis=1)
    nearest = np.divide(-np.sum(low * step, axis=1), square, out=np.zeros(square.size), where=square > 0)
    least = np.linalg.norm(low + np.clip(nearest, 0.0, 1.0)[:, None] * step, axis=1)  # weakest field on the way
    size = np.linalg.norm(y, axis=1)
    near = 4.0 * np.finfo(float).eps
    crosses = (np.maximum(size[1:], size[:-1]) >= 1.0 - near) & (np.minimum(least, np.minimum(size[1:], size[:-1])) <= 1.0 + near)
    hit = crosses & free[1:] & free[:-1] & ((p.ne_m3[1:] > 0) | (p.ne_m3[:-1] > 0)) & (np.diff(p.z_m) > 0)
    return float(p.z_m[1:][hit][0]) if hit.any() else None


def check_resonance(p: Profile, wave: Wave, *, parallel: bool) -> None:
    """Refuse a layer without collisions in which the vertical field is infinite (eps_zz = 0 at some height)."""
    free = p.nu_hz == 0
    if p.b_xyz_t is None:
        eps_zz = isotropic_permittivity(wave.freq_hz, p.ne_m3, p.nu_hz)
        drives = np.full(eps_zz.shape, parallel and wave.s != 0)
    else:
        if (at := _gyroresonance(p, wave.freq_hz, free)) is not None:
            raise InputError(
                f"the wave is at the gyrofrequency just below {at:.6g} m and there are no collisions there: give nu_hz"
            )
        eps = permittivity(wave.freq_hz, p.ne_m3, p.nu_hz, p.b_xyz_t)
        eps_zz = eps[:, 2, 2]
        drives = (np.abs(eps[:, 2, :2]) > 0).any(axis=1) | (wave.s != 0)
    crosses = (eps_zz.real[1:] * eps_zz.real[:-1] <= 0) & free[1:] & free[:-1] & (np.diff(p.z_m) > 0) & (drives[1:] | drives[:-1])
    if crosses.any():
        z = p.z_m[1:][crosses][0]
        raise InputError(
            f"the vertical electric field is infinite just below {z:.6g} m (its permittivity passes through zero) and takes up "
            "energy however small the collision frequency is: give nu_hz"
        )


def _magnus(matrix: Matrix, seg: IntArray, lo: FloatArray, hi: FloatArray, h_m: FloatArray) -> tuple[ComplexArray, FloatArray]:
    """Step matrix exp(Omega) of the fourth-order Magnus method (Iserles et al. 2000, Acta Numerica, from memory), and the norm of Omega."""
    mid, off = 0.5 * (lo + hi), (hi - lo) / np.sqrt(12.0)
    a, b = matrix(seg, mid - off), matrix(seg, mid + off)
    h = h_m[:, None, None]
    omega = 0.5 * h * (a + b) - h * h * np.sqrt(3.0) / 12.0 * (a @ b - b @ a)
    norm = np.abs(omega).sum(axis=-1).max(axis=-1)
    small = norm <= MAX_NORM  # also False for NaN: the step is then refused
    return exponential(np.where(small[:, None, None], omega, 0.0)), np.where(small, norm, np.inf)


def _try_steps(matrix: Matrix, seg: IntArray, lo: FloatArray, hi: FloatArray, h_m: FloatArray) -> tuple[Scattering, FloatArray]:
    """Each step in two halves, and its estimated error from the comparison with one whole step."""
    mid = 0.5 * (lo + hi)
    whole, norm = _magnus(matrix, seg, lo, hi, h_m)
    low, high = (from_transfer(_magnus(matrix, seg, a, b, 0.5 * h_m)[0]) for a, b in ((lo, mid), (mid, hi)))
    both = join(low, high)
    gap = [np.abs(a - b).max(axis=(-1, -2)) for a, b in zip(both, from_transfer(whole), strict=True)]
    return both, np.where(np.isfinite(norm), np.max(gap, axis=0) / 15.0, np.inf)


def _choose_basis(state: Matrix, z_m: FloatArray, wave: Wave, *, parallel: bool) -> tuple[FloatArray, IntArray, IntArray]:
    """Waves in which the layer needs the fewest first steps, the segments, and the number of steps in each.

    The amplitudes used inside the layer may belong to waves of any impedance. Those of the incident wave are a poor choice at grazing
    incidence, where the electric and the magnetic field of a wave differ much in size.
    """
    seg = np.flatnonzero(np.diff(z_m) > 0)
    ends = [state(seg, np.full(seg.size, f)) for f in (0.25, 0.75)]
    best = None
    for c in (wave.c, *_IMPEDANCES):
        basis = wave_basis(c, magnetised=ends[0].shape[-1] > 2, parallel=parallel)  # noqa: PLR2004
        inverse = np.linalg.inv(basis)
        size = np.maximum(*(np.abs(inverse @ a @ basis).sum(axis=-1).max(axis=-1) for a in ends))
        count = np.maximum(np.ceil(np.diff(z_m)[seg] * size / MAX_NORM), 1.0)
        if best is None or count.sum() < best[1].sum():
            best = basis, count
    assert best is not None
    if not best[1].sum() < np.iinfo(np.int32).max:
        raise ConvergenceError(f"the layer needs {best[1].sum():.3g} steps: it is too many wavelengths thick for this solver")
    return best[0], seg, best[1].astype(np.intp)


def _cut(seg: IntArray, n: IntArray) -> tuple[IntArray, FloatArray, FloatArray]:
    """Segments, and the fractions of them where each of ``n`` equal steps begins and ends."""
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return np.repeat(seg, n), k / np.repeat(n, n), (k + 1) / np.repeat(n, n)


def _junction(low: FloatArray, high: FloatArray) -> Scattering:
    """Change from the waves ``low`` to the waves ``high``, as a layer without thickness."""
    return from_transfer(np.asarray(np.linalg.solve(high, low)[None], dtype=np.complex128))


@dataclass(frozen=True)
class Steps:
    """A layer cut into thin ones, with a junction to free space at the bottom (segment -1) and at the top (segment n)."""

    s: Scattering
    segment: IntArray
    basis: FloatArray
    """Waves between the junctions, as columns of the state."""
    error: float


def solve_layer(p: Profile, wave: Wave, tolerance: float, limit: float, *, parallel: bool = False) -> Steps:
    """Scattering matrices of the steps from bottom to top, with the sum of their estimated errors."""
    state = state_system(p, wave, parallel=parallel)
    basis, seg, n = _choose_basis(state, p.z_m, wave, parallel=parallel)
    if n.sum() > limit:
        raise ConvergenceError(
            f"the layer needs {n.sum():.3g} steps, more than layers1d.max_steps = {limit:g}: raise it, or use a thinner layer"
        )
    inverse = np.linalg.inv(basis)

    def matrix(seg: IntArray, frac: FloatArray) -> ComplexArray:
        return np.asarray(inverse @ state(seg, frac) @ basis)

    s, segment, error = _refine(matrix, p.z_m, _cut(seg, n), tolerance, limit)
    outside = wave_basis(wave.c, magnetised=p.b_xyz_t is not None, parallel=parallel)
    parts = _junction(outside, basis), s, _junction(basis, outside)
    whole = Scattering(*(np.concatenate(a) for a in zip(*parts, strict=True)))
    return Steps(whole, np.concatenate([[-1], segment, [p.z_m.size]]), basis, error)


def _refine(
    matrix: Matrix, z_m: FloatArray, first: tuple[IntArray, FloatArray, FloatArray], tolerance: float, limit: float
) -> tuple[Scattering, IntArray, float]:
    """Halve steps until each meets the tolerance; return them in order, their segments and the sum of their errors."""
    seg, lo, hi = first
    done: list[tuple[Scattering, IntArray, FloatArray]] = []
    total, count = 0.0, 0
    for _ in range(_MAX_HALVINGS):
        s, err = _try_steps(matrix, seg, lo, hi, (hi - lo) * np.diff(z_m)[seg])
        good = err <= tolerance
        done.append((s.take(good), seg[good], lo[good]))
        total, count = total + float(err[good].sum()), count + int(good.sum())
        seg, lo, hi = seg[~good], lo[~good], hi[~good]
        if seg.size == 0:
            where = np.concatenate([d[1] for d in done]), np.concatenate([d[2] for d in done])
            order = np.lexsort((where[1], where[0]))
            return (
                Scattering(*(np.concatenate(a)[order] for a in zip(*(d[0] for d in done), strict=True))),
                where[0][order],
                total,
            )
        if count + 2 * seg.size > limit:
            break
        mid = 0.5 * (lo + hi)
        seg, lo, hi = np.tile(seg, 2), np.concatenate([lo, mid]), np.concatenate([mid, hi])
    raise ConvergenceError(
        f"{seg.size} steps near z = {z_m[seg[0]] + lo[0] * np.diff(z_m)[seg[0]]:.6g} m still have errors above "
        f"layers1d.step_tolerance = {tolerance:g}. If this is a resonance with very few collisions, raise nu_hz to about 1 s^-1: the "
        "result then differs from the limit of no collisions only by about nu/omega. Otherwise raise layers1d.step_tolerance."
    )
