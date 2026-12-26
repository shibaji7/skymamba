# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The layered-medium solver against closed forms: Epstein, slab (Fresnel and Airy sums), linear layer (Airy function), magnetised slabs."""

import mpmath
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.special import airy

from skymamba.errors import ConvergenceError, GridError, InputError
from skymamba.fullwave import layers1d as fw
from skymamba.ionosphere.analytic import EpsteinLayer
from skymamba.parameters import load_parameters

from . import closed_forms as cf

C = 299792458.0
QE, ME, EPS0 = 1.602176634e-19, 9.1093837139e-31, 8.8541878188e-12
B0 = 4.5e-5


def density(x, f):
    """Density with (fp/f)^2 = x."""
    return np.asarray(x) * (2 * np.pi * f) ** 2 * EPS0 * ME / QE**2


def slab(eps, incidence_deg, k0d, parallel):
    """Reflection and transmission of a slab: Fresnel coefficients summed over all internal reflections (Born and Wolf, section 1.6)."""
    s, c = np.sin(np.radians(incidence_deg)), np.cos(np.radians(incidence_deg))
    q = np.sqrt(complex(eps - s * s))
    q = -q if q.imag > 0 else q
    r = (eps * c - q) / (eps * c + q) if parallel else (c - q) / (c + q)
    p = np.exp(-1j * k0d * q)
    return r * (1 - p * p) / (1 - r * r * p * p), (1 - r * r) * p / (1 - r * r * p * p)


@pytest.mark.parametrize(
    ("f", "fc", "a_km"),
    [
        (5e6, 4e6, 0.02),
        (5e6, 5.5e6, 0.02),
        (3e6, 1e6, 0.005),
        (5e6, 5.2e6, 0.1),
        (5e6, 4.8e6, 0.5),
        (8e6, 7.9e6, 0.8),
        (5e6, 6e6, 0.4),
    ],
)
def test_epstein_layer(f, fc, a_km):
    """The error is that of straight lines between the samples: 4 times smaller for half the spacing, and nothing else is left."""
    exact = cf.epstein_reflection_transmission(f, fc, a_km)
    layer = EpsteinLayer(peak_ne_m3=float(density((fc / f) ** 2, f)), peak_km=105.0, scale_km=a_km)
    found = []
    for n in (8001, 16001):
        cut = fw.vertical_profile(layer, 1e3 * (105.0 + a_km * np.linspace(-20, 20, n)))
        r = fw.reflection_transmission(cut.z_m, cut.ne_m3, f, incidence_deg=0.0)
        found.append([r.reflected_power, np.log(r.transmitted_power)])
        assert abs(r.absorbed_power) < 1e-10
    limit = (4 * np.array(found[1]) - found[0]) / 3
    assert found[1] == pytest.approx([exact[0], np.log(exact[1])], abs=2e-5 * max(1, -np.log(exact[1])))
    assert limit == pytest.approx([exact[0], np.log(exact[1])], abs=2e-9 * max(1, -np.log(exact[1])))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("incidence", [0.0, 35.0, 70.0, 85.0])
@pytest.mark.parametrize(("x", "z"), [(0.3, 0.0), (0.9, 0.0), (1.7, 0.0), (6.0, 0.0), (0.9, 0.05), (1.7, 0.3)])
def test_slab(x, z, incidence, parallel):
    f, d = 5e6, 130.0
    pol = "parallel" if parallel else "perpendicular"
    r, t = slab(1 - x / (1 - 1j * z), incidence, 2 * np.pi * f / C * d, parallel)
    a = fw.reflection_transmission([0, d], density(x, f), f, incidence_deg=incidence, nu_hz=2 * np.pi * f * z, polarisation=pol)
    assert a.reflection == pytest.approx(r, abs=1e-12)
    assert a.transmission == pytest.approx(t, abs=1e-12)
    if z == 0:
        assert abs(a.absorbed_power) < 1e-12


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    ("f", "x", "d", "incidence"),
    [
        (3e6, 0.99, 5e4, 85.0),
        (5e6, 0.99, 5e4, 85.0),
        (5e6, 0.5, 300.0, 89.9999),
        (5e6, 0.0, 300.0, 89.9999),
        (5e6, 3.0, 5e4, 89.99),
    ],
)
def test_grazing_incidence_and_index_near_zero(f, x, d, incidence, parallel):
    """Electric and magnetic field differ much in size: E/(Z0 H) from 1e-6 to 100."""
    r, t = slab(1 - x, incidence, 2 * np.pi * f / C * d, parallel)
    pol = "parallel" if parallel else "perpendicular"
    a = fw.reflection_transmission([0, d], density(x, f), f, incidence_deg=incidence, polarisation=pol)
    assert a.reflection == pytest.approx(r, abs=1e-10)
    assert a.transmission == pytest.approx(t, abs=1e-10)
    assert abs(a.absorbed_power) < 1e-10


def test_grazing_incidence_with_a_field():
    f = 4e6
    r, t = booker_slab(rotated_tensor(0.6, 0.01, (0.3, -0.2, 0.9), f), 89.99, 2 * np.pi * f / C * 200)
    b = B0 * np.array([0.3, -0.2, 0.9]) / np.linalg.norm([0.3, -0.2, 0.9])
    a = fw.reflection_transmission_magnetised(
        [0, 200], density(0.6, f), f, b_enu_t=b, azimuth_deg=90.0, incidence_deg=89.99, nu_hz=0.01 * 2 * np.pi * f
    )
    assert np.allclose(a.reflection, r, atol=1e-10)
    assert np.allclose(a.transmission, t, atol=1e-10)


def test_unreachable_accuracy_says_what_to_change():
    """A pole within nu/omega = 3e-14 of the heights is beyond double precision."""
    args = {"incidence_deg": 30.0, "polarisation": "parallel"}
    with pytest.raises(ConvergenceError, match="raise nu_hz to about 1"):
        fw.reflection_transmission([0, 30], [0, density(2, 5e6)], 5e6, nu_hz=1e-6, **args)
    with pytest.raises(ConvergenceError, match="raise it, or use a thinner layer"):
        fw.reflection_transmission([0, 1e8], density(0.5, 5e6), 5e6, **args)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("d", [50.0, 150.0, 400.0, 3000.0])
def test_tunnelling_keeps_its_relative_accuracy(d, parallel):
    """Transmitted power from 2e-5 to 1e-313 through an evanescent slab."""
    f = 5e6
    r, t = slab(1 - 2.2, 20.0, 2 * np.pi * f / C * d, parallel)
    a = fw.reflection_transmission(
        [0, d], density(2.2, f), f, incidence_deg=20.0, polarisation="parallel" if parallel else "perpendicular"
    )
    assert a.transmission == pytest.approx(t, rel=1e-11)
    assert a.reflection == pytest.approx(r, abs=1e-12)
    assert abs(a.absorbed_power) < 1e-10


def test_jump_inside_a_profile():
    """Two slabs with a gap of free space, joined by the sum over reflections between them."""
    f, k = 5e6, 2 * np.pi * 5e6 / C
    r, t = slab(1 - 0.6, 30.0, k * 40, False)
    gap = np.exp(-1j * k * np.cos(np.radians(30.0)) * 25)
    ne = density(0.6, f) * np.array([1, 1, 0, 0, 1, 1])
    a = fw.reflection_transmission([0, 40, 40, 65, 65, 105], ne, f, incidence_deg=30.0)
    assert a.transmission == pytest.approx(t * t * gap / (1 - (r * gap) ** 2), abs=1e-12)


def linear_layer_reflection(k, length, z):
    """Layer X = height/length from free space, collisions Z: E = Ai((k^2/(length U))^(1/3) (height - length U)), matched at the base."""
    u = 1 - 1j * z
    g = (k * k / (length * u)) ** (1 / 3)
    ai, dai = (
        complex(mpmath.airyai(-g * length * u, derivative=n)) for n in (0, 1)
    )  # scipy's complex airy keeps only about 1e-10
    slope = g * dai / (1j * k)
    return (ai + slope) / (ai - slope)


@pytest.mark.parametrize("z", [0.0, 1e-3, 0.02])
@pytest.mark.parametrize("length", [300.0, 2000.0])
def test_linear_layer(length, z):
    f, k = 5e6, 2 * np.pi * 5e6 / C
    a = fw.reflection_transmission(
        [0, 4 * length], [0, density(4, f)], f, incidence_deg=0.0, nu_hz=2 * np.pi * f * z, params=load_parameters()
    )
    assert a.reflection == pytest.approx(linear_layer_reflection(k, length, z), abs=1e-10)
    if z == 0:
        assert abs(a.absorbed_power) < 1e-10


def test_reflection_phase_is_the_phase_integral_less_a_quarter_turn():
    """Phase 2 k int n dh - pi/2 = 4 k L/3 - pi/2.

    What is left out: 5/(24 k L) from the next term of the Airy function, and 1/(8 k L) reflected by the change of slope at the base.
    """
    f, k = 5e6, 2 * np.pi * 5e6 / C
    for length in (500.0, 5000.0):
        a = fw.reflection_transmission([0, 2 * length], [0, density(2, f)], f, incidence_deg=0.0)
        turn = np.angle(a.reflection * np.exp(1j * (4 / 3 * k * length - np.pi / 2)))
        assert abs(turn) < (5 / 24 + 1 / 8) / (k * length)


@pytest.mark.parametrize("incidence", [0.0, 50.0])
def test_weak_absorption_is_the_phase_integral(incidence):
    """T = exp(2 k int Im q dh). The next term of the expansion is of order (1/(k a))^2 = 9e-7 here, times the absorption exponent."""
    f, a, z = 5e6, 1.0e4, 2e-3
    k, s2 = 2 * np.pi * f / C, np.sin(np.radians(incidence)) ** 2
    h = np.linspace(-20, 20, 20001)
    r = fw.reflection_transmission(h * a, density(0.3, f) / np.cosh(h) ** 2, f, incidence_deg=incidence, nu_hz=z * 2 * np.pi * f)
    loss = 2 * k * a * quad(lambda u: np.sqrt(1 - s2 - 0.3 / np.cosh(u) ** 2 / (1 - 1j * z)).imag, -20, 20, epsabs=1e-13)[0]
    assert loss < -0.5
    assert np.log(r.transmitted_power) == pytest.approx(loss, abs=3e-6)
    assert r.reflected_power < 1e-12


def test_reciprocity_without_a_field():
    """The same transmission from above; reflection differs when there are collisions."""
    z = np.array([0, 30, 60, 200.0])
    ne = density([0.1, 0.9, 0.2, 0.7], 5e6)
    a, b = (
        fw.reflection_transmission(zz, n, 5e6, incidence_deg=40.0, nu_hz=3e6, polarisation="parallel")
        for zz, n in ((z, ne), (200 - z[::-1], ne[::-1]))
    )
    assert a.transmission == pytest.approx(b.transmission, abs=1e-12)
    assert abs(a.reflection - b.reflection) > 0.01


def resonant_layer(incidence, z_path):
    """Parallel wave on X = height/L (0 to 2 L), then free space: hy'' form integrated along a path above or below the pole X = 1."""
    k, s = 2 * np.pi * 5e6 / C, np.sin(np.radians(incidence))
    c, length = np.cos(np.radians(incidence)), 30.0

    def rhs(p, y):
        z, dz = z_path(p)
        eps = 1 - z / length
        return [-1j * k * (1 - s * s / eps) * y[1] * dz, -1j * k * eps * y[0] * dz]

    sol = solve_ivp(rhs, (1, 0), np.array([c, 1.0 + 0j]), rtol=1e-11, atol=1e-13)
    ex, hy = sol.y[:, -1]
    up, down = 0.5 * (hy + ex / c), 0.5 * (hy - ex / c)
    return down / up, 1 / up


def test_resonance_absorption():
    """Energy is lost at X = 1 in the limit of no collisions. Reference: the collisionless equation on a path round the pole.

    With collisions the pole is at z = L (1 - i Z), below the real axis, so the path goes above it.
    """
    r, t = resonant_layer(35.0, lambda p: (60 * p + 1j * 12 * np.sin(np.pi * p), 60 + 1j * 12 * np.pi * np.cos(np.pi * p)))
    assert 1 - abs(r) ** 2 - abs(t) ** 2 > 0.2
    args = {"incidence_deg": 35.0, "polarisation": "parallel"}
    found = []
    for z in (1e-4, 1e-5):
        a = fw.reflection_transmission([0, 60], [0, density(2, 5e6)], 5e6, nu_hz=z * 2 * np.pi * 5e6, **args)
        found.append([a.reflection, a.transmission])
    limit = (10 * np.array(found[1]) - found[0]) / 9  # the difference is proportional to Z; what is left is Z^2
    assert np.allclose(limit, [r, t], atol=1e-7)
    with pytest.raises(InputError, match="give nu_hz"):
        fw.reflection_transmission([0, 60], [0, density(2, 5e6)], 5e6, **args)


# --- magnetic field ---------------------------------------------------------------------------------------------------------------------


def gyro(f):
    return QE * B0 / ME / (2 * np.pi * f)


@pytest.mark.parametrize(("x", "z"), [(0.4, 0.0), (0.9, 0.0), (0.95, 0.02), (3.0, 0.0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_field_along_the_wave(x, z, sign):
    """Two circular waves with n^2 = 1 - X/(U +- Y), each a slab of its own (Faraday rotation when both propagate)."""
    f, d, y, u = 4e6, 700.0, gyro(4e6), 1 - 1j * z
    (rp, tp), (rm, tm) = (slab(1 - x / (u + s * y), 0.0, 2 * np.pi * f / C * d, False) for s in (1, -1))
    a = fw.reflection_transmission_magnetised(
        [0, d], density(x, f), f, b_enu_t=(0, 0, sign * B0), incidence_deg=0.0, nu_hz=z * 2 * np.pi * f
    )
    # E = (1, +i) belongs to U + Y for a field along the wave: E_x = 1 gives E_y = i (t+ - t-)/2
    co, cross = (tp + tm) / 2, sign * 1j * (tp - tm) / 2
    assert np.allclose(a.transmission, [[co, cross], [-cross, co]], atol=1e-11)
    co, cross = (rp + rm) / 2, sign * 1j * (rp - rm) / 2
    assert np.allclose(a.reflection, [[co, cross], [cross, -co]], atol=1e-11)  # a parallel amplitude is -E_x going down
    if z == 0:
        assert np.allclose(a.absorbed_power, 0, atol=1e-11)


def test_faraday_rotation():
    """High frequency: the plane turns by k d (n- - n+)/2, about X Y k d/2, from x towards -y (electrons' sense) for B along the wave."""
    f, d, x = 2e7, 5000.0, 0.05
    y, k = gyro(f), 2 * np.pi * f / C
    a = fw.reflection_transmission_magnetised([0, d], density(x, f), f, b_enu_t=(0, 0, B0), incidence_deg=0.0)
    expected = k * d * (np.sqrt(1 - x / (1 + y)) - np.sqrt(1 - x / (1 - y))) / 2
    ey_over_ex = (a.transmission[0, 1] / a.transmission[1, 1]).real
    assert ey_over_ex == pytest.approx(np.tan(expected), rel=2e-3)  # internal reflections: (X/4)^2 = 2e-4 in amplitude
    assert expected == pytest.approx(k * d * x * y / 2, rel=0.05)


@pytest.mark.parametrize(("x", "z"), [(0.4, 0.0), (0.8, 0.0), (0.95, 0.02), (2.5, 0.0)])
def test_field_across_the_wave(x, z):
    """Ordinary wave (E along B): n^2 = 1 - X/U. Extraordinary: 1 - X (U - X)/(U (U - X) - Y^2)."""
    f, d, y, u = 4e6, 200.0, gyro(4e6), 1 - 1j * z
    kd = 2 * np.pi * f / C * d
    (ro, to), (rx, tx) = (slab(e, 0.0, kd, False) for e in (1 - x / u, 1 - x * (u - x) / (u * (u - x) - y * y)))
    a = fw.reflection_transmission_magnetised(
        [0, d], density(x, f), f, b_enu_t=(0, B0, 0), azimuth_deg=90.0, incidence_deg=0.0, nu_hz=z * 2 * np.pi * f
    )
    assert np.allclose(a.transmission, np.diag([to, tx]), atol=1e-11)
    assert np.allclose(a.reflection, np.diag([ro, -rx]), atol=1e-11)


def rotated_tensor(x, z, b_unit, f):
    """`closed_forms.dielectric_tensor`, whose third axis is the field, turned into the axes of ``b_unit``."""
    e3 = np.asarray(b_unit) / np.linalg.norm(b_unit)
    e1 = np.cross([0.3, 0.8, 0.1], e3)
    e1 /= np.linalg.norm(e1)
    q = np.stack([e1, np.cross(e3, e1), e3])
    return q.T @ cf.dielectric_tensor(x, gyro(f), z) @ q


def booker_slab(eps, incidence, k0d):
    """Slab with any tensor: roots of det(k k^T - k^2 + eps) = 0, their fields, and continuity of E and H at the two faces (8 equations)."""
    s, c = np.sin(np.radians(incidence)), np.cos(np.radians(incidence))

    def wave_matrix(q):
        k = np.array([s, 0, q])
        return np.outer(k, k) - (k @ k) * np.eye(3) + eps

    at = np.exp(2j * np.pi * np.arange(5) / 5)  # the determinant is a quartic in q: found from five values
    quartic = np.linalg.solve(np.vander(at, 5), [np.linalg.det(wave_matrix(q)) for q in at])
    roots = sorted(np.roots(quartic), key=lambda q: q.imag - 1e-9 * q.real)

    def tangential(k, e):
        h = np.cross(k, e)
        return np.array([e[0], e[1], h[0], h[1]])

    inner = [tangential(np.array([s, 0, q]), np.linalg.svd(wave_matrix(q))[2][-1].conj()) for q in roots]
    up = [tangential(np.array([s, 0, c]), e) for e in ([0, 1, 0], [c, 0, -s])]
    down = [tangential(np.array([s, 0, -c]), e) for e in ([0, 1, 0], [-c, 0, -s])]
    phase = np.array([np.exp(-1j * k0d * q) for q in roots])
    # waves that grow upwards are normalised at the top, the others at the bottom
    grows = np.abs(phase) > 1
    low, high = np.where(grows, 1 / phase, 1), np.where(grows, 1, phase)
    m = np.zeros((8, 8), complex)
    m[:4, :2], m[4:, 2:4] = -np.array(down).T, -np.array(up).T
    m[:4, 4:], m[4:, 4:] = np.array(inner).T * low, np.array(inner).T * high
    rhs = np.concatenate([np.array(up).T, np.zeros((4, 2))])
    sol = np.linalg.solve(m, rhs)
    return sol[:2], sol[2:4]


@pytest.mark.parametrize("azimuth", [0.0, 60.0, 200.0])
@pytest.mark.parametrize("incidence", [0.0, 30.0, 75.0])
@pytest.mark.parametrize(("x", "z"), [(0.4, 0.0), (0.4, 0.05), (0.9, 0.01), (2.5, 0.0), (5.0, 0.2)])
def test_oblique_magnetised_slab(x, z, incidence, azimuth):
    f, d = 4e6, 160.0
    b = B0 * np.array([0.2, 0.5, -0.8]) / np.linalg.norm([0.2, 0.5, -0.8])
    a = np.radians(azimuth)
    in_wave_axes = [b[0] * np.sin(a) + b[1] * np.cos(a), -b[0] * np.cos(a) + b[1] * np.sin(a), b[2]]
    r, t = booker_slab(rotated_tensor(x, z, in_wave_axes, f), incidence, 2 * np.pi * f / C * d)
    out = fw.reflection_transmission_magnetised(
        [0, d], density(x, f), f, b_enu_t=b, incidence_deg=incidence, azimuth_deg=azimuth, nu_hz=z * 2 * np.pi * f
    )
    assert np.allclose(out.reflection, r, atol=1e-10)
    assert np.allclose(out.transmission, t, atol=1e-10)
    if z == 0:
        assert np.allclose(out.absorbed_power, 0, atol=1e-10)


def test_gyrofrequency_inside_a_segment():
    """No warnings of NumPy before the error; the field may also dip to the resonance between two heights where it is stronger."""
    f = float(gyro(1.0))  # the frequency at which B0 is resonant
    for b in (
        [(0, 0, 0.8 * B0), (0, 0, 1.2 * B0)],
        [(2 * B0, 0, 0.9 * B0), (-2 * B0, 0, 0.9 * B0)],
        [(0, 0, B0), (0, 0, 2 * B0)],
    ):
        args = {"z_m": [0, 100], "ne_m3": density(0.5, f), "freq_hz": f, "b_enu_t": b, "incidence_deg": 0.0}
        with pytest.raises(InputError, match="gyrofrequency"):
            fw.reflection_transmission_magnetised(**args)
        a = fw.reflection_transmission_magnetised(**args, nu_hz=1e4)
        assert (a.absorbed_power > 0).all()


def smooth_layer(b, *, upside_down=False):
    z = np.linspace(0, 300, 301)
    ne, nu = density(0.8, 4e6) * np.exp(-(((z - 120) / 60) ** 2)), 2e6 * np.exp(-z / 100)
    if upside_down:
        ne, nu = ne[::-1], nu[::-1]
    return fw.reflection_transmission_magnetised(z, ne, 4e6, b_enu_t=b, incidence_deg=40.0, nu_hz=nu, azimuth_deg=90.0)


def test_reciprocity_with_a_field():
    """The response is that of the reversed path in the reversed field, transposed; off-diagonal elements change sign with these axes.

    From E1 x H2 - E2 x H1 = const with waves a, b (perpendicular, up and down) and p, q (parallel): a2 b1 - a1 b2 + p1 q2 - p2 q1 = const.

    Turning the reversed problem about the vertical (reflection) or about y (transmission) brings it back to a wave going up along x.
    """
    b, sign = B0 * np.array([0.5, 0.3, -0.7]), np.array([[1, -1], [-1, 1]])
    a = smooth_layer(b)
    assert np.allclose(smooth_layer(b * [1, 1, -1]).reflection.T * sign, a.reflection, atol=1e-11)
    assert np.allclose(smooth_layer(b * [1, -1, 1], upside_down=True).transmission.T * sign, a.transmission, atol=1e-11)
    assert abs(a.reflection[0, 1] + a.reflection[1, 0]) > 1e-3
    assert (a.absorbed_power > 0.01).all()


def test_thick_magnetised_layer_loses_nothing():
    """Smooth, many wavelengths thick, both characteristic waves reflected."""
    z = np.linspace(0, 6000, 601)
    ne = density(3.0, 4e6) * np.exp(-(((z - 3000) / 1000) ** 2))
    a = fw.reflection_transmission_magnetised(z, ne, 4e6, b_enu_t=(0, 0, -B0), incidence_deg=0.0)
    assert np.allclose(a.absorbed_power, 0, atol=1e-10)


def test_resonances_need_collisions():
    f = 4e6
    with pytest.raises(InputError, match="give nu_hz"):
        fw.reflection_transmission_magnetised([0, 90], [0, density(2, f)], f, b_enu_t=(0, 1e-5, 4e-5), incidence_deg=0.0)
    with pytest.raises(InputError, match="gyrofrequency"):
        fw.reflection_transmission_magnetised([0, 90], 1e9, QE * B0 / ME / 2 / np.pi, b_enu_t=(0, 0, B0), incidence_deg=0.0)


# --- field inside -----------------------------------------------------------------------------------------------------------------------


def test_field_in_a_linear_layer():
    """The standing wave is the Airy function."""
    f, k, length = 5e6, 2 * np.pi * 5e6 / C, 400.0
    z = np.linspace(0, 1600, 161)
    e = fw.layer_field(z, density(z / length, f), f, incidence_deg=0.0)
    ai = airy((k * k / length) ** (1 / 3) * (z - length))[0]
    assert np.allclose(e.e_v_m[:, 1] / e.e_v_m[0, 1], ai / ai[0], rtol=0, atol=1e-10)
    deep = slice(60, 100)
    assert np.allclose(e.e_v_m[deep, 1] / e.e_v_m[60, 1], ai[deep] / ai[60], rtol=1e-9)
    assert e.e_v_m[0, 1] == pytest.approx(1 + linear_layer_reflection(k, length, 0.0), abs=1e-10)


def test_field_in_a_slab_with_both_polarisations():
    """Ex, Ey, hz continuous at the faces, eps Ez too; and the loss of the upward energy flow is the heating of the electrons."""
    f, eps, incidence, w = 5e6, 1 - 0.6 / (1 - 0.1j), 40.0, 2 * np.pi * 5e6
    s, c = np.sin(np.radians(incidence)), np.cos(np.radians(incidence))
    z = np.linspace(0, 80, 801)
    field = fw.layer_field(z, density(0.6, f), f, incidence_deg=incidence, nu_hz=0.1 * w, incident=(1.0, 0.5j))
    e, h = field.e_v_m, field.h_a_m
    perp, par = (
        fw.reflection_transmission([0, 80], density(0.6, f), f, incidence_deg=incidence, nu_hz=0.1 * w, polarisation=p)
        for p in ("perpendicular", "parallel")
    )
    assert e[0, 1] == pytest.approx(1 + perp.reflection, abs=1e-12)
    assert e[0, 0] == pytest.approx(0.5j * c * (1 - par.reflection), abs=1e-12)
    assert eps * e[0, 2] == pytest.approx(-0.5j * s * (1 + par.reflection), abs=1e-12)
    assert e[-1, 1] == pytest.approx(perp.transmission, abs=1e-12)
    assert np.allclose(h[:, 2], s * e[:, 1] / fw.Z0_OHM)
    up = 0.5 * np.real(e[:, 0] * h[:, 1].conj() - e[:, 1] * h[:, 0].conj())
    heat = -0.5 * w * EPS0 * eps.imag * np.sum(np.abs(e) ** 2, axis=1)
    assert up[0] - up[-1] == pytest.approx(np.trapezoid(heat, z), rel=1e-5)
    assert field.z_km[-1] == 0.08


def test_field_passes_a_jump():
    f = 5e6
    field = fw.layer_field([0, 20, 20, 50], density([0.2, 0.2, 0.7, 0.7], f), f, incidence_deg=30.0, incident=(0.3, 1.0))
    assert np.allclose(field.e_v_m[1, :2], field.e_v_m[2, :2])
    assert np.allclose(field.h_a_m[1], field.h_a_m[2])
    assert 0.8 * field.e_v_m[1, 2] == pytest.approx(0.3 * field.e_v_m[2, 2])


# --- interface --------------------------------------------------------------------------------------------------------------------------


def test_shapes_and_free_space():
    f = np.array([[2e6, 3e6, 4e6]])
    a = fw.reflection_transmission([0, 100], 0.0, f, incidence_deg=60.0)
    assert a.reflection.shape == a.error.shape == (1, 3)
    assert np.allclose(a.transmission, np.exp(-2j * np.pi * f / C * 50), atol=1e-13)
    b = fw.reflection_transmission_magnetised([0, 100], 0.0, f, incidence_deg=60.0, b_enu_t=(0, 0, B0))
    assert b.transmitted_power.shape == (1, 3, 2, 2)
    assert np.allclose(b.absorbed_power, 0)


def test_the_error_estimate_is_honest():
    """A coarse tolerance: the estimate is not smaller than the difference from the exact answer."""
    f, k, length = 5e6, 2 * np.pi * 5e6 / C, 300.0
    exact = linear_layer_reflection(k, length, 0.0)
    loose = load_parameters(overrides={"layers1d.step_tolerance": 1e-5})
    a = fw.reflection_transmission([0, 900], [0, density(3, f)], f, incidence_deg=0.0, params=loose)
    assert 1e-9 < abs(a.reflection - exact) < 3 * a.error


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"incidence_deg": 90.0}, InputError),
        ({"incidence_deg": -1.0}, InputError),
        ({"freq_hz": 0.0}, InputError),
        ({"ne_m3": [1e9, -1.0]}, InputError),
        ({"ne_m3": [1e9, 1e9, 1e9]}, InputError),
        ({"ne_m3": [1e9, np.nan]}, InputError),
        ({"z_m": [10.0, 0.0]}, GridError),
        ({"z_m": [0.0, 0.0]}, GridError),
        ({"z_m": 0.0}, GridError),
        ({"polarisation": "circular"}, ValueError),
        ({"z_m": [0.0, 1e9]}, ConvergenceError),
        ({"params": load_parameters(overrides={"layers1d.max_steps": 20}), "ne_m3": [0.0, 1e12]}, ConvergenceError),
    ],
)
def test_bad_input(change, error):
    a = {"z_m": [0.0, 100.0], "ne_m3": [1e9, 1e9], "freq_hz": 5e6, "incidence_deg": 0.0} | change
    with pytest.raises(error):
        fw.reflection_transmission(**a)


def test_bad_field():
    with pytest.raises(InputError, match="b_enu_t"):
        fw.reflection_transmission_magnetised([0, 1], 1e9, 5e6, b_enu_t=(0, 1), incidence_deg=0.0)
