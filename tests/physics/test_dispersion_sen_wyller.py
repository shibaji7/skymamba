# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Sen-Wyller index against direct integration over the electron speeds and its limits."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.physics import appleton_hartree as ah
from skymamba.physics import sen_wyller as sw
from skymamba.units import density_from_plasma_frequency_m3, gyrofrequency_hz

F = 3.0e6
W = 2 * np.pi * F
O, X, ISO = Mode.O, Mode.X, Mode.ISOTROPIC  # noqa: E741
GAMMA_5_2, GAMMA_7_2 = 0.75 * np.sqrt(np.pi), 1.875 * np.sqrt(np.pi)


def plasma(x, y=0.0, theta=0.0):
    return {
        "ne_m3": density_from_plasma_frequency_m3(F * np.sqrt(x)),
        "b_t": F * np.asarray(y) / gyrofrequency_hz(1.0),
        "theta_deg": theta,
    }


def c_quad(p, y):
    """C_p(y) by adaptive quadrature, with x = y t^2 below the bend at x = y and x = t^2 above it."""
    norm = {1.5: GAMMA_5_2, 2.5: GAMMA_7_2}[p]
    pw = 2 * p + 1

    def f(t):
        return 2 * t**pw * np.exp(-t * t) / (t**4 + y * y)

    bend = min(np.sqrt(y), 9.0)
    parts = [
        quad(f, a, b, epsabs=0, epsrel=1e-12, limit=400)[0] for a, b in ((0, bend), (bend, 2 * bend), (2 * bend, 2 * bend + 9))
    ]
    return sum(parts) / norm


@pytest.mark.parametrize("p", [1.5, 2.5])
def test_collision_integrals_against_quadrature(p):
    y = 10 ** np.linspace(-6, 5, 89)
    y = np.concatenate([y, [39.0, 39.999, 40.0, 40.001, 41.0]])
    ref = np.array([c_quad(p, v) for v in y])
    assert abs(sw.collision_integral(p, y) / ref - 1).max() < 1e-9


def test_collision_integrals_limits():
    # C_3/2(0) = Gamma(1/2)/Gamma(5/2), C_5/2(0) = Gamma(3/2)/Gamma(7/2), and y^2 C_p -> 1
    assert sw.collision_integral(1.5, 0.0) == pytest.approx(4 / 3, rel=1e-15)
    assert sw.collision_integral(2.5, 0.0) == pytest.approx(4 / 15, rel=1e-15)
    assert np.allclose(sw.collision_integral(1.5, np.array([-1e6, 1e6])) * 1e12, 1.0, rtol=1e-10)
    with pytest.raises(InputError, match="order"):
        sw.collision_integral(2.0, 1.0)


def tensor_pair(x, y, z, theta):
    """n^2 pair from the tensor averaged by quadrature over u = m v^2/2kT, with collision rate z u and weight u^3/2 e^-u."""

    def mean(q):
        return complex(q * c_quad(1.5, abs(q) / z) / z**2 if q else 0.0, 2.5 * c_quad(2.5, max(abs(q) / z, 1e-12)) / z)

    plus, minus, par = mean(1 + y), mean(1 - y), mean(1.0)
    s, d = 1 - x * (plus + minus) / 2, x * (minus - plus) / 2
    eps = np.array([[s, -1j * d, 0], [1j * d, s, 0], [0, 0, 1 - x * par]])
    t = np.radians(theta)
    basis = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0]])
    m = basis @ np.linalg.inv(eps) @ basis.T
    return 1 / np.linalg.eigvals(m), m


def test_index_and_polarisation_against_the_averaged_tensor():
    rng = np.random.default_rng(5)
    for _ in range(250):
        x, y, theta, z = rng.uniform(0, 3), rng.uniform(0.02, 2.5), rng.uniform(1, 179), 10 ** rng.uniform(-2.5, 1.5)
        ref, m = tensor_pair(x, y, z, theta)
        n2 = np.array([sw.refractive_index_squared(F, mode=k, nu_m_hz=z * W, **plasma(x, y, theta)) for k in (O, X)])
        err = min(abs(n2 / ref - 1).max(), abs(n2 / ref[::-1] - 1).max())
        assert err < 1e-9
        for k, q in zip((O, X), n2, strict=True):
            v = np.array([1.0, sw.polarisation(F, mode=k, nu_m_hz=z * W, **plasma(x, y, theta))])
            assert np.allclose(m @ v, v / q, rtol=0, atol=1e-8 * np.linalg.norm(v) * max(abs(1 / q), 1))


def test_without_collisions_it_is_the_cold_plasma():
    rng = np.random.default_rng(6)
    x, y, theta = rng.uniform(0, 3, 3000), rng.uniform(0, 2.5, 3000), rng.uniform(0, 180, 3000)
    for mode in Mode:
        p = plasma(x, y, theta)
        cold = ah.refractive_index(F, mode=mode, **p)
        assert np.array_equal(sw.refractive_index(F, mode=mode, **p), cold)
        # nu_m tiny but not zero runs through the Sen-Wyller equations themselves
        tiny = sw.refractive_index_squared(F, mode=mode, nu_m_hz=1e-14 * W, **p)
        assert np.median(abs(tiny / cold**2 - 1)) < 1e-13
        assert (abs(tiny / cold**2 - 1) < 1e-8).all()


@pytest.mark.parametrize("theta", [0.0, 25.0, 70.0, 90.0, 155.0])
@pytest.mark.parametrize("mode", list(Mode))
def test_high_frequency_limit_is_five_halves(mode, theta):
    """nu_m << |omega - omegaB|: Appleton-Hartree with nu = 5/2 nu_m, in value to second order and in absorption to first."""
    p = plasma(0.4, 0.3, theta)
    for z in (1e-3, 1e-5):
        a = sw.refractive_index(F, mode=mode, nu_m_hz=z * W, **p)
        b = ah.refractive_index(F, mode=mode, nu_hz=2.5 * z * W, **p)
        assert abs(a / b - 1) < 40 * z**2
        assert a.imag / b.imag == pytest.approx(1, abs=100 * z**2 + 1e-9)


@pytest.mark.parametrize("theta", [0.0, 25.0, 70.0, 90.0])
@pytest.mark.parametrize("mode", list(Mode))
def test_low_frequency_limit_is_three_halves(mode, theta):
    """nu_m >> |omega +- omegaB|: Appleton-Hartree with nu = 3/2 nu_m in the leading absorption (the correction goes as 1/sqrt(z))."""
    p = plasma(0.4, 0.3, theta)
    z = np.array([1e4, 1e6, 1e8])
    a = 1 - sw.refractive_index_squared(F, mode=mode, nu_m_hz=z * W, **p)
    b = 1 - ah.refractive_index_squared(F, mode=mode, nu_hz=1.5 * z * W, **p)
    assert (abs(a.imag / b.imag - 1) < 5 / np.sqrt(z)).all()


def test_labels_join_the_cold_plasma_continuously():
    """O and X stay the same waves as nu_m grows from zero, for X < 1, at every angle and on both sides of the gyrofrequency."""
    z = np.concatenate([[0.0], np.geomspace(1e-6, 30, 6001)])
    for y in (0.2, 0.7, 1.3, 2.0):
        for theta in (0.0, 15.0, 50.0, 85.0, 90.0, 130.0):
            for x in (0.1, 0.6, 0.95):
                if abs(1 - x - y * y) < 0.1:
                    continue
                o, e = (1 / (1 - sw.refractive_index_squared(F, mode=m, nu_m_hz=z * W, **plasma(x, y, theta))) for m in (O, X))
                stay, swap = abs(np.diff(o)) + abs(np.diff(e)), abs(o[1:] - e[:-1]) + abs(e[1:] - o[:-1])
                assert (stay <= swap).all()


@pytest.mark.parametrize("z", [0.003, 0.1, 1.0, 10.0])
@pytest.mark.parametrize("theta", [0.0, 12.0, 45.0, 90.0, 170.0])
def test_labels_are_continuous_in_density_and_angle(z, theta):
    y = 0.35
    x = np.linspace(1e-3, 4, 8001)
    o, e = (1 / (1 - sw.refractive_index_squared(F, mode=m, nu_m_hz=z * W, **plasma(x, y, theta))) for m in (O, X))
    stay, swap = abs(np.diff(x * o)) + abs(np.diff(x * e)), abs((x * o)[1:] - (x * e)[:-1]) + abs((x * e)[1:] - (x * o)[:-1])
    assert (stay <= swap + 1e-12).all()
    t = np.linspace(0, 180, 6001)
    o, e = (sw.refractive_index_squared(F, mode=m, nu_m_hz=z * W, **plasma(0.6, y, t)) for m in (O, X))
    assert (abs(np.diff(o)) + abs(np.diff(e)) <= abs(o[1:] - e[:-1]) + abs(e[1:] - o[:-1]) + 1e-12).all()


def test_waves_decay():
    rng = np.random.default_rng(7)
    x, y, theta = rng.uniform(0, 3, 5000), rng.uniform(0, 2.5, 5000), rng.uniform(0, 180, 5000)
    for mode in Mode:
        n = sw.refractive_index(F, mode=mode, nu_m_hz=W * 10 ** rng.uniform(-6, 3, 5000), **plasma(x, y, theta))
        assert (n.imag <= 0).all() and (n.real >= 0).all()


@pytest.mark.parametrize("x", [0.3, 0.5, 1.5])
@pytest.mark.parametrize("theta", [1.0, 45.0, 90.0])
def test_at_the_gyrofrequency_with_few_collisions(x, theta):
    """a(1-Y) grows as 1/nu_m there. Its terms alone leave sin^2 n^4 - (2 q sin^2 + e (1 + cos^2)) n^2 + 2 q e = 0, q = 1-X/2, e = 1-X."""
    s2 = np.sin(np.radians(theta)) ** 2
    q, e = 1 - x / 2, 1 - x
    pair = np.sort(np.roots([s2, -(2 * q * s2 + e * (2 - s2)), 2 * q * e]).real)
    for z in (1e-14, 1e-12, 1e-10):
        got = [complex(sw.refractive_index_squared(F, mode=m, nu_m_hz=z * W, **plasma(x, 1.0, theta))) for m in (O, X)]
        assert np.allclose(np.sort(np.real(got)), pair, rtol=1e-8, atol=0)
        assert np.max(np.imag(got)) <= 0


def test_waves_never_grow_near_the_gyrofrequency():
    x, y, z, theta = np.meshgrid(
        [0.5, 1.0, 2.0], [0.3, 0.9999, 1.0, 1.0001, 1.5], 10.0 ** np.arange(-14, 3), [0.0, 1.0, 45.0, 90.0, 180.0]
    )
    for m in (O, X):
        assert (sw.refractive_index_squared(F, mode=m, nu_m_hz=z * W, **plasma(x, y, theta)).imag <= 0).all()


def test_group_index_against_a_high_order_difference():
    """Tenth-order central difference of n(f) with density, field and nu_m fixed.

    The averages contain abs(omega - omega_B)^(3/2), so the points of the difference must stay on one side of the gyrofrequency.
    """
    rng = np.random.default_rng(8)
    k = np.arange(1, 6)
    weight = np.array([5 / 6, -5 / 21, 5 / 84, -5 / 504, 1 / 1260])
    for _ in range(200):
        x, y, theta, z = rng.uniform(0, 0.9), rng.uniform(0.02, 1.8), rng.uniform(0, 180), 10 ** rng.uniform(-1, 1)
        p = plasma(x, y, theta) | {"nu_m_hz": z * W}
        h = min(2e-3, abs(1 - y) / 20)
        for mode in Mode:
            up, down = (sw.refractive_index(F * (1 + s * h * k), mode=mode, **p) for s in (1, -1))
            ref = sw.refractive_index(F, mode=mode, **p) + (weight * (up - down)).sum() / h
            assert sw.group_index(F, mode=mode, **p) == pytest.approx(ref, rel=1e-8)


def weak_field_polarisation(x, y, z, theta):
    """rho of O from the transverse wave equation, with the differences of the tensor written as single integrals (no cancellation).

    With U = 1 - i z u and < > the mean over energies: (a(1-Y) - a(1+Y))/2 = <Y/(U^2 - Y^2)> and
    (a(1-Y) + a(1+Y))/2 - a(1) = <Y^2/(U (U^2 - Y^2))>.
    rho = i r then solves r^2 + 2 k r - 1 = 0 (for theta below 90 the root with positive real part).
    """

    def mean(g):
        f = lambda t: 2 * t**4 * np.exp(-t * t) * g(1 - 1j * z * t * t) / GAMMA_5_2  # noqa: E731
        cuts = [0, 0.1, 0.5, 1, 2, 4, 9]
        parts = [quad(f, a, b, epsabs=0, epsrel=1e-12, complex_func=True)[0] for a, b in pairwise(cuts)]
        return sum(parts)

    d, e = y * mean(lambda u: 1 / (u * u - y * y)), y * y * mean(lambda u: 1 / (u * (u * u - y * y)))
    par = mean(lambda u: 1 / u)
    k = np.sin(np.radians(theta)) ** 2 * (e - x * ((par + e) * e - d * d)) / (2 * np.cos(np.radians(theta)) * d * (1 - x * par))
    root = np.sqrt(1 + k * k)
    return 1j * max((1 / (k + root), 1 / (k - root)), key=lambda r: r.real)  # -k +- root without cancellation for large k


@pytest.mark.parametrize("z", [1e-4, 0.01, 0.05, 0.3, 2.0, 50.0])
@pytest.mark.parametrize("theta", [10.0, 30.0, 80.0, 89.9, 89.9999])
def test_polarisation_in_a_weak_field(z, theta):
    for y in (1e-15, 1e-8, 1e-5, 1e-3, 0.009, 0.011, 0.1):
        ref = weak_field_polarisation(0.4, y, z, theta)
        p = plasma(0.4, y, theta) | {"nu_m_hz": z * W}
        assert sw.polarisation(F, mode=O, **p) == pytest.approx(ref, rel=1e-8)
        assert sw.polarisation(F, mode=X, **p) == pytest.approx(1 / ref, rel=1e-8)


@pytest.mark.parametrize("theta", [0.0, 30.0, 90.0, 150.0, 180.0])
@pytest.mark.parametrize("nu", [1e2, 1e6, 1e9])
def test_weak_field_joins_no_field(theta, nu):
    """n^2 and the group index leave their field-free values by no more than the order of Y, for fields from 1e-18 to 1e-6 T."""
    b = np.geomspace(1e-18, 1e-6, 121)
    y = gyrofrequency_hz(b) / 5e6
    for f in (sw.refractive_index, sw.refractive_index_squared, sw.group_index):
        free = f(5e6, 1e11, mode=ISO, nu_m_hz=nu)
        o, e = (f(5e6, 1e11, mode=m, nu_m_hz=nu, b_t=b, theta_deg=theta) for m in (O, X))
        assert (abs(o - free) < 3 * y + 1e-14).all() and (abs(e - free) < 3 * y + 1e-14).all()
        # O and X part symmetrically: their mean stays within the order of Y^2
        assert (abs(0.5 * (o + e) - free) < 5 * y**2 + 1e-14).all()
    rho = [sw.polarisation(5e6, 1e11, mode=m, nu_m_hz=nu, b_t=b, theta_deg=theta) for m in (O, X)]
    if theta == 90:
        assert (rho[0] == 0).all() and np.isinf(rho[1]).all()
    else:
        s = np.sign(90 - theta)
        assert (abs(rho[0] - 1j * s) < y).all() and (abs(rho[1] + 1j * s) < y).all()


def test_weak_field_examples():
    n = sw.refractive_index(5e6, 1e11, mode=O, nu_m_hz=100, b_t=1e-14, theta_deg=90)
    assert n == pytest.approx(0.8231 - 1.56e-6j, abs=1e-4) and n.imag == pytest.approx(-1.56e-6, rel=1e-2)
    assert sw.polarisation(5e6, 1e11, mode=X, nu_m_hz=1e6, b_t=1e-16, theta_deg=30) == pytest.approx(-1j, abs=1e-9)


def test_infinite_collision_rate_stops_the_electrons():
    p = {"b_t": 5e-5, "theta_deg": np.array([0.0, 30.0, 90.0, 180.0]), "nu_m_hz": np.inf}
    for mode in Mode:
        assert (sw.refractive_index(F, 1e11, mode=mode, **p) == 1).all()
        assert (sw.group_index(F, 1e11, mode=mode, **p) == 1).all()
    assert np.allclose(sw.polarisation(F, 1e11, mode=O, **p), [1j, 1j, 0, -1j])


@pytest.mark.parametrize(("coupling_x", "coupling_theta"), [(2.05, 85.76), (13.554, 89.83)])
def test_there_can_be_two_coupling_points(coupling_x, coupling_theta):
    """Y = 0.3, nu_m = omega: O and X meet twice. Beyond a point the labels swap at its angle, before it they do not."""

    def pair(x, theta):
        return [sw.refractive_index_squared(F, mode=m, nu_m_hz=W, **plasma(x, 0.3, theta)) for m in (O, X)]

    o, e = pair(coupling_x, coupling_theta)
    far = pair(coupling_x, 80.0)
    assert abs(o - e) < 0.15 * abs(far[0] - far[1])
    for x, swapped in ((0.97 * coupling_x, False), (1.03 * coupling_x, True)):
        (o1, e1), (o2, e2) = pair(x, coupling_theta - 0.02), pair(x, coupling_theta + 0.02)
        assert (abs(o1 - o2) + abs(e1 - e2) > abs(o1 - e2) + abs(e1 - o2)) == swapped


def test_group_index_without_collisions():
    p = plasma(np.linspace(0, 0.7, 15), 0.25, 40.0)
    for mode in Mode:
        assert np.array_equal(sw.group_index(F, mode=mode, **p), ah.group_index(F, mode=mode, **p))
        assert np.allclose(sw.group_index(F, mode=mode, nu_m_hz=1e-12 * W, **p), ah.group_index(F, mode=mode, **p), rtol=1e-10)


def test_edges():
    assert (sw.refractive_index_squared(F, 0.0, mode=X, nu_m_hz=1e6, b_t=np.array([0, 1e-4]), theta_deg=30.0) == 1).all()
    assert np.isnan(sw.refractive_index(F, np.nan, mode=O, nu_m_hz=1e6))
    near = sw.refractive_index_squared(F, 1e10, mode=O, nu_m_hz=1e6, b_t=1e-16, theta_deg=30.0)
    assert near == pytest.approx(sw.refractive_index_squared(F, 1e10, mode=ISO, nu_m_hz=1e6), rel=1e-9)
    assert sw.polarisation(F, 1e10, mode=O, nu_m_hz=np.array([0.0, 1e6]), b_t=1e-5, theta_deg=0.0) == pytest.approx(1j)
    with pytest.raises(InputError, match="mode"):
        sw.polarisation(F, 1e10, mode=ISO, nu_m_hz=1e6)
    with pytest.raises(InputError, match="nu_m_hz"):
        sw.refractive_index(F, 1e10, mode=O, nu_m_hz=-1.0)
