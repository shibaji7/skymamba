# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Cold-plasma refractive index against the dielectric tensor, textbook limits and 60-digit arithmetic (none of it from the module)."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import sindg

from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.physics import _ratios
from skymamba.physics import appleton_hartree as ah
from skymamba.units import density_from_plasma_frequency_m3, gyrofrequency_hz

from . import closed_forms as cf

F = 6.0e6
O, X = Mode.O, Mode.X  # noqa: E741


def plasma(x, y=0.0, z=0.0, theta=0.0):
    """Arguments of the public functions for given X, Y, Z."""
    return {
        "ne_m3": density_from_plasma_frequency_m3(F * np.sqrt(x)),
        "nu_hz": 2 * np.pi * F * np.asarray(z),
        "b_t": F * np.asarray(y) / gyrofrequency_hz(1.0),
        "theta_deg": theta,
    }


def n2(mode, x, y=0.0, z=0.0, theta=0.0):
    return ah.refractive_index_squared(F, mode=mode, **plasma(x, y, z, theta))


def pair_error(a, b, ref):
    """Largest relative difference of the unlabelled pair (a, b) from the pair ref."""
    e1 = np.maximum(abs(a / ref[0] - 1), abs(b / ref[1] - 1))
    e2 = np.maximum(abs(a / ref[1] - 1), abs(b / ref[0] - 1))
    return np.minimum(e1, e2)


def follow(values):
    """Order the pairs in ``values`` (steps, 2) so that each column changes smoothly from its first row."""
    out = [np.asarray(values[0])]
    for v in values[1:]:
        guess = out[-1] if len(out) == 1 else 2 * out[-1] - out[-2]
        swap = abs(v - guess).sum() > abs(v[::-1] - guess).sum()
        out.append(v[::-1] if swap else v)
    return np.array(out)


def test_random_grid_against_the_tensor():
    rng = np.random.default_rng(1)
    n = 6000
    x, y, theta = rng.uniform(0, 3, n), rng.uniform(0, 2.5, n), rng.uniform(0, 180, n)
    z = np.where(rng.random(n) < 0.3, 0.0, 10 ** rng.uniform(-5, 1, n))
    ref = np.array([cf.refractive_index_squared(*p) for p in zip(x, y, theta, z, strict=True)]).T
    assert pair_error(n2(O, x, y, z, theta), n2(X, x, y, z, theta), ref).max() < 1e-9


def test_across_the_field():
    x, y = np.array([0.2, 0.7, 1.5, 2.5]), 0.3
    assert np.allclose(n2(O, x, y, theta=90.0), 1 - x, rtol=1e-13)
    assert np.allclose(n2(X, x, y, theta=90.0), 1 - x * (1 - x) / (1 - x - y**2), rtol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 180.0])
def test_along_the_field(theta):
    x, y = np.array([0.0, 0.2, 0.7, 0.99]), 0.3
    assert np.allclose(n2(O, x, y, theta=theta), 1 - x / (1 + y), rtol=1e-13)
    assert np.allclose(n2(X, x, y, theta=theta), 1 - x / (1 - y), rtol=1e-12)


@pytest.mark.parametrize(
    ("x", "y", "z"), [(0.5, 0.25, 0.0), (0.95, 0.2, 0.01), (0.8, 0.4, 0.5), (0.6, 1.6, 0.3), (0.3, 0.2, 4.0)]
)
def test_labels_are_continuous_in_angle_below_x_1(x, y, z):
    """Follow the tensor roots from 90 degrees, where O is the one without the field, to both field directions."""
    for end in (0.0, 180.0):
        theta = np.linspace(90.0, end, 4001)
        roots = np.array([cf.refractive_index_squared(x, y, t, z) for t in theta])
        if abs(roots[0, 0] - (1 - x / (1 - 1j * z))) > 1e-9:
            roots[0] = roots[0, ::-1]
        tracked = follow(roots)
        assert np.allclose(n2(O, x, y, z, theta), tracked[:, 0], rtol=1e-9)
        assert np.allclose(n2(X, x, y, z, theta), tracked[:, 1], rtol=1e-9)
        assert tracked[-1, 0] == pytest.approx(1 - x / (1 - 1j * z + y), rel=1e-9)


@pytest.mark.parametrize("ratio", [0.0, 0.5, 0.95, 1.05, 2.0, 20.0])
@pytest.mark.parametrize("theta", [10.0, 45.0, 140.0])
def test_labels_are_continuous_through_x_1(theta, ratio):
    """A label follows one wave as X grows, on both sides of the critical collision frequency wB sin^2/(2 cos)."""
    y = 0.3
    zc = y * np.sin(np.radians(theta)) ** 2 / (2 * abs(np.cos(np.radians(theta))))
    x = 1 + np.linspace(-1, 1, 20000) ** 3 * 0.8  # the tensor has no inverse exactly at X = 1, Z = 0
    roots = np.array([cf.refractive_index_squared(v, y, theta, ratio * zc) for v in x])
    first = n2(O, x[0], y, ratio * zc, theta)
    if abs(roots[0, 0] - first) > abs(roots[0, 1] - first):
        roots[0] = roots[0, ::-1]
    # follow 1/(1 - n^2), which has no pole here
    tracked = 1 - 1 / follow(1 / (1 - roots))
    assert np.allclose(n2(O, x, y, ratio * zc, theta), tracked[:, 0], rtol=1e-7)
    assert np.allclose(n2(X, x, y, ratio * zc, theta), tracked[:, 1], rtol=1e-7)


def test_what_o_becomes_above_x_1_near_the_field():
    """Below the critical collision frequency O is turned back at X = 1 near the field; above it O goes on to X = 1 + Y."""
    y, theta, x = 0.3, 5.0, 1.1
    zc = y * np.sin(np.radians(theta)) ** 2 / (2 * np.cos(np.radians(theta)))
    through, stopped = 1 - x / (1 + y), 1 - x / (1 - y)
    assert n2(O, x, y, 0.5 * zc, theta) == pytest.approx(stopped, abs=0.05)
    assert n2(O, x, y, 1.5 * zc, theta) == pytest.approx(through, abs=0.05)
    assert n2(X, x, y, 0.5 * zc, theta) == pytest.approx(through, abs=0.05)
    assert n2(X, x, y, 1.5 * zc, theta) == pytest.approx(stopped, abs=0.05)
    # exactly along the field the critical frequency is zero, so O goes on even without collisions
    assert n2(O, x, y, 0.0, 0.0) == pytest.approx(through, rel=1e-12)


@pytest.mark.parametrize("theta", [20.0, 60.0, 90.0, 120.0, 160.0])
def test_reflection_conditions(theta):
    y = 0.25
    assert n2(O, 1.0, y, theta=theta) == pytest.approx(0.0, abs=1e-14)
    assert n2(X, 1 - y, y, theta=theta) == pytest.approx(0.0, abs=1e-14)
    assert n2(X, 1 + y, y, theta=theta) == pytest.approx(0.0, abs=1e-14)
    below = np.linspace(0, 0.9999, 200)
    assert (n2(O, below, y, theta=theta).real > 0).all()
    assert (n2(X, below * (1 - y), y, theta=theta).real > 0).all()


def test_reflection_height_in_a_layer():
    """Turning points of a linear layer ne = slope (h - 100 km), solved by bisection, against X = 1 and X = 1 - Y."""
    y, slope = 0.25, float(density_from_plasma_frequency_m3(F)) / 80.0

    def turning(mode):
        lo, hi = 100.0, 190.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            q = ah.refractive_index_squared(
                F, slope * (mid - 100), mode=mode, b_t=y * F / gyrofrequency_hz(1.0), theta_deg=35.0
            ).real
            lo, hi = (mid, hi) if q > 0 else (lo, mid)
        return lo

    assert turning(O) == pytest.approx(180.0, abs=1e-9)
    # X resonates (n^2 changes sign) above its reflection, so search below it
    assert turning(Mode.ISOTROPIC) == pytest.approx(180.0, abs=1e-9)
    h = np.array([160.0 - 1e-6, 160.0 + 1e-6])
    q = ah.refractive_index_squared(F, slope * (h - 100), mode=X, b_t=y * F / gyrofrequency_hz(1.0), theta_deg=35.0).real
    assert q[0] > 0 > q[1]


def test_waves_decay():
    rng = np.random.default_rng(2)
    x, y, theta = rng.uniform(0, 3, 5000), rng.uniform(0, 2.5, 5000), rng.uniform(0, 180, 5000)
    for z in (0.0, 1e-9, 0.01, 3.0):
        for mode in Mode:
            n = ah.refractive_index(F, mode=mode, **plasma(x, y, z, theta))
            assert (n.imag <= 0).all() and (n.real >= 0).all()
            assert np.allclose(n**2, n2(mode, x, y, z, theta), rtol=1e-12)
    assert ah.refractive_index(F, mode=O, **plasma(2.0)) == pytest.approx(-1j)


# --- group index -------------------------------------------------------------------------------------------------------------------


def exact(mode, x, y, theta, f_ratio):
    """n^2 at frequency ``f_ratio`` times the nominal one, to 60 digits, from A n^4 - B n^2 + C = 0 (Stix 1992, ch. 1), Z = 0."""
    x, y = Decimal(x) / f_ratio**2, Decimal(y) / f_ratio
    # cos and sin^2 at the angles used below, exactly
    c2 = {30.0: Decimal(3) / 4, 45.0: Decimal(1) / 2, 60.0: Decimal(1) / 4, 90.0: Decimal(0)}[theta]
    s2 = 1 - c2
    r, l_, p = 1 - x / (1 + y), 1 - x / (1 - y), 1 - x
    s = (r + l_) / 2
    a, b, c = s * s2 + p * c2, r * l_ * s2 + p * s * (1 + c2), p * r * l_
    root = (b * b - 4 * a * c).sqrt()
    # At 90 degrees O is p = (b + (ps - rl)) / 2a, and ps - rl = x y^2/(1 - y^2) > 0 for y < 1, so it is +root there. The root never
    # vanishes for x < 1, so the sign is the same at every angle.
    return (b + root) / (2 * a) if mode is O else (b - root) / (2 * a)


def exact_group_index(mode, x, y, theta):
    with localcontext() as ctx:
        ctx.prec = 60
        h = Decimal(10) ** -20
        n = exact(mode, x, y, theta, Decimal(1)).sqrt()
        up, down = (exact(mode, x, y, theta, 1 + d) for d in (h, -h))
        return float(n + (up - down) / (2 * h) / (2 * n))


@pytest.mark.parametrize("theta", [30.0, 45.0, 60.0, 90.0])
@pytest.mark.parametrize("gap", [0.5, 1e-2, 1e-5, 1e-9, 1e-13])
def test_group_index_close_to_reflection(theta, gap):
    """1e-13 from reflection the answer still has 10 digits when X itself is exact."""
    y = 0.21875
    for mode, x in ((O, 1 - gap), (X, (1 - y) * (1 - gap))):
        r = _ratios.from_xyz(np.array(x), np.array(y), np.array(0.0), theta)
        got = ah._group(mode, r)
        # X = (1 - y)(1 - gap) is rounded: compare at the rounded value
        assert got.real == pytest.approx(exact_group_index(mode, float(x), y, theta), rel=1e-10)


def tensor_group_index(mode, x, y, z, theta):
    """Group index from the tensor alone, with derivatives by Cauchy's formula on a circle in the complex frequency plane.

    1/n^2 = q is an eigenvalue of the 2 x 2 transverse part of eps^-1, so q^2 - T q + D = 0 with T its trace and D its determinant. Unlike
    n^2 these have neither resonances nor branch points: only the cut-offs of eps limit the circle.
    """
    t = np.radians(theta)
    basis = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0]])

    def invariants(f):
        m = basis @ np.linalg.inv(cf.dielectric_tensor(x / f**2, y / f, z / f)) @ basis.T
        return np.array([np.trace(m), np.linalg.det(m)])

    count = 24
    radius = min(1e-2, 0.05 * min(abs(1 - 1j * z - x + c) for c in (0, y, -y)))
    circle = np.exp(2j * np.pi * np.arange(count) / count)
    dt, dd = np.mean([invariants(1 + radius * c) / c for c in circle], axis=0) / radius
    trace, _ = invariants(1.0)
    q = 1 / min(cf.refractive_index_squared(x, y, theta, z), key=lambda v: abs(v - n2(mode, x, y, z, theta)))
    n = np.sqrt(1 / q)
    n = n if n.imag < 0 else -n
    return n - (dt * q - dd) / (2 * q - trace) / (2 * n * q * q)


def test_group_index_with_collisions():
    rng = np.random.default_rng(3)
    for _ in range(1000):
        x, y, theta, z = rng.uniform(0.01, 3), rng.uniform(0.02, 0.8), rng.uniform(5, 175), 10 ** rng.uniform(-4, 0.5)
        ref = {m: tensor_group_index(m, x, y, z, theta) for m in (O, X)}
        for m, v in ref.items():
            assert ah.group_index(F, mode=m, **plasma(x, y, z, theta)) == pytest.approx(v, rel=1e-9)


def test_isotropic_group_index_is_the_inverse():
    x = np.array([0.0, 0.3, 0.9, 1 - 1e-6])
    n = ah.refractive_index(F, mode=Mode.ISOTROPIC, **plasma(x, 0.3, 0.0, 40.0))
    ng = ah.group_index(F, mode=Mode.ISOTROPIC, **plasma(x, 0.3, 0.0, 40.0))
    assert np.allclose(n * ng, 1.0, rtol=1e-14) and np.allclose(n.real**2, 1 - x, rtol=1e-9)


def test_virtual_height_of_a_parabolic_layer():
    fc, h0, ym = 8.0e6, 200.0, 100.0
    top = ym * (1 - np.sqrt(1 - (F / fc) ** 2))

    def slowness(w):  # height = h0 + top - w^2 removes the singularity at reflection
        x = (fc / F) ** 2 * (1 - (1 - (top - w * w) / ym) ** 2)
        return 2 * w * ah.group_index(F, density_from_plasma_frequency_m3(F * np.sqrt(x)), mode=Mode.ISOTROPIC).real

    delay, _ = quad(slowness, 1e-6, np.sqrt(top), epsabs=1e-9)
    assert h0 + delay == pytest.approx(cf.parabolic_virtual_height_km(F, fc, h0, ym), abs=1e-3)


# --- polarisation ------------------------------------------------------------------------------------------------------------------


def test_polarisation_solves_the_wave_equation():
    """With E = (1, rho) across the wave normal, the transverse part of eps^-1 D is E / n^2 (tensor from the closed forms)."""
    rng = np.random.default_rng(4)
    for _ in range(300):
        x, y, theta, z = rng.uniform(0.05, 2.5), rng.uniform(0.05, 2), rng.uniform(1, 179), 10 ** rng.uniform(-4, 0.5)
        t = np.radians(theta)
        basis = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0]])
        m = basis @ np.linalg.inv(cf.dielectric_tensor(x, y, z)) @ basis.T
        for mode in (O, X):
            v = np.array([1.0, ah.polarisation(F, mode=mode, **plasma(x, y, z, theta))])
            q = n2(mode, x, y, z, theta)
            assert np.allclose(m @ v, v / q, rtol=0, atol=1e-8 * np.linalg.norm(v) * max(abs(1 / q), 1))


def test_polarisation_limits():
    p = {m: ah.polarisation(F, mode=m, **plasma(0.4, 0.3, 0.0, np.array([0.0, 90.0, 180.0]))) for m in (O, X)}
    # along the field X turns with the electrons: about B, from e1 to e2, E2 = -i E1 for exp(+i omega t)
    assert np.allclose(p[X][[0, 2]], [-1j, 1j]) and np.allclose(p[O][[0, 2]], [1j, -1j])
    assert p[O][1] == 0 and np.isinf(p[X][1])
    with pytest.raises(InputError, match="mode"):
        ah.polarisation(F, 1e11, mode=Mode.ISOTROPIC)


# --- edges -------------------------------------------------------------------------------------------------------------------------


def test_free_space_and_no_field():
    theta = np.linspace(0, 180, 19)
    for mode in Mode:
        for y in (0.0, 0.5, 1.0, 1.5):
            assert (n2(mode, 0.0, y, 0.0, theta) == 1).all()
            assert (ah.group_index(F, mode=mode, **plasma(0.0, y, 0.0, theta)) == 1).all()
        assert np.allclose(n2(mode, 0.4, 0.0, 0.1, theta), 1 - 0.4 / (1 - 0.1j), rtol=1e-14)
        assert np.allclose(n2(mode, 0.4, 1e-9, 0.1, theta), 1 - 0.4 / (1 - 0.1j), rtol=1e-8)


def test_exact_singular_points():
    r = _ratios.from_xyz(np.array(0.5), np.array(1.0), np.array(0.0), 0.0)
    assert ah._squared(X, r) == np.inf and ah._group(X, r) == np.inf
    r = _ratios.from_xyz(np.array(1.0), np.array(0.3), np.array(0.0), 40.0)
    assert ah._squared(O, r) == 0 and ah._group(O, r) == np.inf
    r = _ratios.from_xyz(np.array(1.0), np.array(0.3), np.array(0.0), 0.0)
    assert ah._squared(O, r) == pytest.approx(0.3 / 1.3)


def appleton(mode, x, y, theta):
    """The Appleton-Hartree equation as printed, Z = 0, to 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        x, y, s2 = Decimal(x), Decimal(y), Decimal(float(sindg(theta))) ** 2
        w = 1 - x
        root = (y**4 * s2**2 / 4 + y**2 * (1 - s2) * w**2).sqrt()
        return float(1 - x * w / (w - y**2 * s2 / 2 + (root if mode is O else -root)))


@pytest.mark.parametrize("y", [1.0, 1 - 1e-9, 1 + 1e-9])
@pytest.mark.parametrize("theta", [1e-6, 1e-3, 0.1, 179.9])
def test_at_the_gyrofrequency_near_the_field(y, theta):
    for x in (0.5, 2.0):
        for mode in (O, X):
            r = _ratios.from_xyz(np.array(x), np.array(y), np.array(0.0), theta)
            assert complex(ah._squared(mode, r)) == pytest.approx(appleton(mode, x, y, theta), rel=1e-9)
            assert not np.isnan(ah._group(mode, r))


def test_never_half_a_nan():
    grid = np.meshgrid([0, 0.5, 1, 2, 3], [0, 1e-300, 1e-12, 0.5, 1, 2], [0, 1e-300, 1, 1e300, np.inf], [0, 1e-9, 30, 90, 180])
    for mode in Mode:
        for f in (ah._squared, ah._group):
            assert not np.isnan(f(mode, _ratios.from_xyz(*grid))).any()


def test_infinite_collision_rate_stops_the_electrons():
    p = {"b_t": 5e-5, "theta_deg": np.array([0.0, 30.0, 90.0, 180.0]), "nu_hz": np.inf}
    for mode in Mode:
        assert (ah.refractive_index(F, 1e11, mode=mode, **p) == 1).all()
        assert (ah.group_index(F, 1e11, mode=mode, **p) == 1).all()
    assert np.allclose(ah.polarisation(F, 1e11, mode=O, **p), [1j, 1j, 0, -1j])


def test_broadcasting_and_nan():
    out = ah.refractive_index(np.array([5e6, 6e6])[:, None], np.array([0.0, 1e11, np.nan]), mode=O, b_t=5e-5, theta_deg=30.0)
    assert out.shape == (2, 3) and out.dtype == complex and np.isnan(out[:, 2]).all() and np.isfinite(out[:, :2]).all()


@pytest.mark.parametrize("bad", [{"freq_hz": 0.0}, {"ne_m3": -1.0}, {"nu_hz": -1.0}, {"b_t": -1e-5}, {"theta_deg": 181.0}])
def test_bad_input(bad):
    good = {"freq_hz": F, "ne_m3": 1e11, "nu_hz": 0.0, "b_t": 5e-5, "theta_deg": 30.0}
    with pytest.raises(InputError, match=next(iter(bad))):
        ah.refractive_index(mode=O, **(good | bad))
