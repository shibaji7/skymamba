# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""O and X rays against quadratures, invariants and an integrator that share no code with the tracer."""

import datetime
from dataclasses import replace

import numpy as np
import pytest
from scipy import constants as si
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, Mode, RayStatus
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, ParabolicLayer
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.physics.appleton_hartree import refractive_index_squared
from skymamba.raytrace import ray3d
from skymamba.raytrace.homing import home
from skymamba.raytrace.magnetoionic import hamiltonian, trace, trace_many, trace_one

X_HZ2 = si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e)  # (plasma frequency)^2 per m^-3
Y_HZ = si.e / (2 * np.pi * si.m_e)  # gyrofrequency per tesla
WAVES = [Mode.O, Mode.X]
AT = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
FIELD = (0.5e-5, 2e-5, -4e-5)


def layer(b=FIELD):
    return ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, b_enu_t=b)


def density(h):
    z = (h - 300.0) / 50.0
    return 1e12 * np.exp(0.5 * (1 - z - np.exp(-z)))


def index_squared(mode, x, y, cos2):
    """Appleton-Hartree as in the textbooks; the upper sign is O."""
    t, l2 = y**2 * (1 - cos2) / (2 * (1 - x)), y**2 * cos2
    return 1 - x / (1 - t + (1 if mode is Mode.O else -1) * np.sqrt(t**2 + l2))


class Dipole:
    """Chapman layer with a wave in it, and a dipole field: everything varies in every direction."""

    dipole = DipoleField(datetime.datetime(2020, 1, 1))

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = layer(None).state(lat_deg, lon_deg, alt_km)
        la, lo, r = np.radians(lat_deg), np.radians(lon_deg), RE_KM + np.asarray(alt_km)
        f, slope = 1 + 0.1 * np.sin(20 * la + 15 * lo), 0.1 * np.cos(20 * la + 15 * lo)
        side = np.stack([15 * slope / (r * np.cos(la)), 20 * slope / r, 0 * r], axis=-1)
        grad = m.grad_ne_m3_km * f[..., None] + m.ne_m3[..., None] * side
        return MediumState(m.ne_m3 * f, grad, 0 * r, b_t=self.dipole.vector_t(lat_deg, lon_deg, alt_km))


class Slab:
    """Flat layer above the plane through (40 N, 80 W), with one field vector in Cartesian axes."""

    up = np.array(
        [
            np.cos(np.radians(40)) * np.cos(np.radians(-80)),
            np.cos(np.radians(40)) * np.sin(np.radians(-80)),
            np.sin(np.radians(40)),
        ]
    )
    field = np.array([1e-5, -2e-5, 3e-5])

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        la, lo = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg))
        zero = np.zeros(la.shape)
        axes = np.stack(
            [
                np.stack([-np.sin(lo), np.cos(lo), zero], -1),
                np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1),
                np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1),
            ],
            -2,
        )
        z = (RE_KM + np.asarray(alt_km)) * (axes[..., 2, :] @ self.up) - RE_KM
        ne, e = density(z), np.exp(-(z - 300) / 50)
        return MediumState(ne, (ne * 0.5 * (e - 1) / 50)[..., None] * (axes @ self.up), zero, b_t=axes @ self.field)


def cartesian(ray):
    """Positions and wave normals of a path in Earth-centred axes."""
    la, lo = np.radians(ray.lat_deg), np.radians(ray.lon_deg)
    e = np.stack([-np.sin(lo), np.cos(lo), 0 * lo], -1)
    n = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    u = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    d = ray.direction
    return (RE_KM + ray.alt_km)[:, None] * u, d[:, :1] * e + d[:, 1:2] * n + d[:, 2:] * u


def index_on(ray, medium):
    """Refractive index at the points of a path."""
    m = medium.state(ray.lat_deg, ray.lon_deg, ray.alt_km)
    b = np.linalg.norm(m.b_t, axis=1)
    cos2 = (np.einsum("ij,ij->i", m.b_t, ray.direction) / b) ** 2
    return np.sqrt(np.maximum(index_squared(ray.mode, X_HZ2 * m.ne_m3 / ray.freq_hz**2, Y_HZ * b / ray.freq_hz, cos2), 0))


@pytest.mark.parametrize("mode", WAVES)
def test_hamiltonian_is_zero_on_the_appleton_hartree_index(mode):
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 0.95 if mode is Mode.X else 3.0, 20000)
    x = rng.uniform(0, 1, y.size) * (1 - y if mode is Mode.X else 1)
    angle = rng.uniform(0, 180, y.size)
    n2 = refractive_index_squared(5e6, x * 25e12 / X_HZ2, mode=mode, b_t=y * 5e6 / Y_HZ, theta_deg=angle).real
    normal = np.stack([np.sin(np.radians(angle)), 0 * angle, np.cos(np.radians(angle))], -1)
    misfit = hamiltonian(mode, x, y[:, None] * [0.0, 0.0, 1.0], np.sqrt(n2)[:, None] * normal).misfit
    assert np.abs(misfit).max() < 1e-9  # the constants of nature are rounded differently


@pytest.mark.parametrize("mode", WAVES)
def test_slopes_of_the_hamiltonian(mode):
    """Against central differences. ``misfit`` is 2 H for O and 2 H / (1 - X - Y^2) for X, also away from a ray."""
    rng = np.random.default_rng(2)
    n, h = 300, 1e-6
    v = np.hstack([rng.uniform(0, 0.5, (n, 1)), rng.uniform(-0.3, 0.3, (n, 3)), rng.uniform(-0.6, 0.6, (n, 3))])

    def value(v):
        k = 1 - v[:, 0] - np.sum(v[:, 1:4] ** 2, axis=1) if mode is Mode.X else 1.0
        return 0.5 * k * hamiltonian(mode, v[:, 0], v[:, 1:4], v[:, 4:]).misfit

    s = hamiltonian(mode, v[:, 0], v[:, 1:4], v[:, 4:])
    slopes = np.column_stack([(value(v + h * e) - value(v - h * e)) / (2 * h) for e in np.eye(7)])
    np.testing.assert_allclose(np.column_stack([s.x, s.y, s.p]), slopes, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("mode", WAVES)
def test_without_a_field_the_rays_are_isotropic(mode):
    kw = AT | {"elevation_deg": [15.0, 50.0, 90.0], "azimuth_deg": 30.0, "freq_hz": 7e6}
    plain = ray3d.trace(layer(None), **kw)
    none = trace(layer((0.0, 0.0, 0.0)), mode=mode, **kw)
    weak = trace(layer((0.0, 1e-11, -1e-11)), mode=mode, **kw)
    for a, b, c in zip(plain, none, weak, strict=True):
        for ray, tol in ((b, 1e-7), (c, 1e-4)):  # Y = 4e-8 delays the echo at reflection by about sqrt(Y) times the scale
            assert ray.status is a.status
            assert ray.mode is mode
            assert ray.group_path_km[-1] == pytest.approx(a.group_path_km[-1], abs=tol)
            assert ray.phase_path_km[-1] == pytest.approx(a.phase_path_km[-1], abs=tol)
            assert ray.lat_deg[-1] == pytest.approx(a.lat_deg[-1], abs=tol / 100)


@pytest.mark.parametrize("b", [FIELD, (0.0, 3e-5, 0.0), (0.0, 1e-5, 5e-5)])
@pytest.mark.parametrize("mode", WAVES)
def test_vertical_incidence(mode, b):
    """Reflection at X = 1 or 1 - Y; group path from the group index; sideways shift from the slope of the index with the angle."""
    f, b_abs = 5e6, float(np.linalg.norm(b))
    y, dip = Y_HZ * b_abs / f, np.arcsin(b[2] / b_abs)

    def index(h, freq=f, tilt=0.0):
        """For a wave normal turned from the vertical by ``tilt`` towards the horizontal part of the field."""
        return np.sqrt(index_squared(mode, X_HZ2 * density(h) / freq**2, y * f / freq, np.sin(dip + tilt) ** 2))

    top = brentq(lambda h: X_HZ2 * density(h) / f**2 - (1 if mode is Mode.O else 1 - y), 100, 300, xtol=1e-12)
    ray = trace_one(layer(b), f, 90.0, 0.0, mode=mode, **AT)
    assert ray.landed
    assert ray.meta["apex_km"] == pytest.approx(top, abs=1e-6)

    def group(u):  # h = top - u^2 takes away the infinite index at the top
        h, d = top - u * u, 1e-10
        return 2 * u * (index(h) + f * index(h, f + 1j * d).imag / d)  # complex step: no rounding error

    low = 1e-3
    expected = 2 * quad(group, low, np.sqrt(top - 80), limit=300, epsabs=1e-7)[0] + 2 * 80 + 2 * low * group(low)
    assert ray.group_path_km[-1] == pytest.approx(expected, abs=1e-4)

    def sideways(u):
        h, d = top - u * u, 1e-20
        return -2 * u * index(h, tilt=1j * d).imag / d / index(h) / (RE_KM + h)

    shift = quad(sideways, low, np.sqrt(top - 80), limit=300, epsabs=1e-12)[0] + low * sideways(low)
    to_field = np.array([b[0], b[1]]) / np.hypot(b[0], b[1])
    i = np.argmax(ray.alt_km)
    moved = np.radians([(ray.lon_deg[i] + 80) * np.cos(np.radians(40)), ray.lat_deg[i] - 40]) @ to_field
    assert moved * RE_KM == pytest.approx(shift * RE_KM, abs=0.02)  # the last point of the path lies up to 0.2 km below the top


def test_o_goes_to_the_pole_and_x_to_the_equator():
    """Vertical sounding in the north, where the field points down and north (Budden 1985, section 10.12)."""
    o, x = (trace_one(layer((0.0, 2e-5, -4e-5)), 5e6, 90.0, 0.0, mode=m, **AT) for m in WAVES)
    assert o.lat_deg.max() - 40 > 0.01
    assert x.lat_deg.min() - 40 < -0.01
    assert o.lat_deg[-1] == pytest.approx(40, abs=1e-7)  # both come back
    assert x.lat_deg[-1] == pytest.approx(40, abs=1e-7)
    south = trace_one(layer((0.0, 2e-5, 4e-5)), 5e6, 90.0, 0.0, mode=Mode.O, tx_lat_deg=-40, tx_lon_deg=0)
    assert south.lat_deg.min() + 40 < -0.01


@pytest.mark.parametrize("mode", WAVES)
def test_poeverlein_in_a_flat_layer(mode):
    """The part of n times the wave normal along the layers is constant, whatever the direction of the field."""
    slab = Slab()
    for ray in trace(slab, 6e6, [20.0, 55.0, 80.0], [10.0, 130.0, 250.0], mode=mode, max_path_km=1200, **AT):
        assert ray.alt_km.max() > 150
        momentum = index_on(ray, slab)[:, None] * cartesian(ray)[1]
        along = momentum - (momentum @ slab.up)[:, None] * slab.up
        near_reflection = index_on(ray, slab) < 0.05  # there the textbook formula itself loses digits
        assert np.abs(along - along[0])[~near_reflection].max() < 1e-8


@pytest.mark.parametrize("mode", WAVES)
def test_snell_invariants_on_the_sphere(mode):
    """With a radial field the whole angular momentum r x p is constant; with a field that has no east part, its polar component."""
    for b, parts in (((0.0, 0.0, -4e-5), [0, 1, 2]), ((0.0, 2e-5, -4e-5), [2])):
        medium = layer(b)
        for ray in trace(medium, 8e6, [10.0, 40.0, 75.0], [30.0, 200.0, 290.0], mode=mode, **AT):
            r, normal = cartesian(ray)
            spin = np.cross(r, index_on(ray, medium)[:, None] * normal)[:, parts] / RE_KM
            assert np.abs(spin - spin[0]).max() < 1e-8


@pytest.mark.parametrize("mode", WAVES)
def test_against_another_integrator(mode):
    """scipy's DOP853 on ``(p^2 - n^2(r, p / |p|)) / 2``, all derivatives by central differences of the textbook index."""
    medium, f = Dipole(), 8e6

    def n2(r, p, freq):
        d = np.linalg.norm(r, axis=-1)
        la, lo = np.arcsin(r[..., 2] / d), np.arctan2(r[..., 1], r[..., 0])
        m = medium.state(np.degrees(la), np.degrees(lo), d - RE_KM)
        e = np.stack([-np.sin(lo), np.cos(lo), 0 * lo], -1)
        n = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
        local = np.stack([np.sum(p * e, -1), np.sum(p * n, -1), np.sum(p * r, -1) / d], -1)
        b2 = np.sum(m.b_t**2, -1)
        cos2 = np.sum(local * m.b_t, -1) ** 2 / b2 / np.sum(p * p, -1)
        return index_squared(mode, X_HZ2 * m.ne_m3 / freq**2, Y_HZ * np.sqrt(b2) / freq, cos2)

    eye, dr, dp, df = np.eye(3), 1e-2, 1e-4, 1e2

    def rate(_, s):
        r, p = s[:3], s[3:]
        points = np.concatenate([r + dr * eye, r - dr * eye, np.tile(r, (8, 1))])
        waves = np.concatenate([np.tile(p, (6, 1)), p + dp * eye, p - dp * eye, [p, p]])
        freq = np.concatenate([np.full(12, f), [f + df, f - df]])
        v = n2(points, waves, freq)
        by_r, by_p, by_f = (v[:3] - v[3:6]) / (2 * dr), (v[6:9] - v[9:12]) / (2 * dp), (v[12] - v[13]) / (2 * df)
        velocity = p - 0.5 * by_p
        group = p @ velocity + 0.5 * f * by_f  # c dt = p . dr/ds - omega dH/domega at fixed p
        return np.concatenate([velocity, 0.5 * by_r]) / group

    ray = trace_one(medium, f, 25.0 if mode is Mode.X else 60.0, 60.0, mode=mode, **AT)
    r, normal = cartesian(ray)
    i = np.flatnonzero(index_on(ray, medium) > 0.05)[::40]
    start, span = np.concatenate([r[0], normal[0]]), (0, ray.group_path_km[-1])
    got = solve_ivp(rate, span, start, "DOP853", ray.group_path_km[i], rtol=1e-10, atol=1e-8, max_step=20)
    assert ray.landed
    assert np.abs(got.y[:3].T - r[i]).max() < 2e-3


@pytest.mark.parametrize("mode", WAVES)
def test_the_way_back(mode):
    """The index is the same for opposite wave normals, so the way back is the same, with the field reversed or not."""
    there = trace_one(Dipole(), 8e6, 35.0, 60.0, mode=mode, **AT)
    d = -there.direction[-1]
    back = {"elevation_deg": np.degrees(np.arcsin(d[2])), "azimuth_deg": np.degrees(np.arctan2(d[0], d[1]))}

    class Reversed(Dipole):
        def state(self, *args, **kw):
            m = super().state(*args, **kw)
            return replace(m, b_t=-m.b_t)

    for medium in (Dipole(), Reversed()):
        ray = trace_one(medium, 8e6, **back, mode=mode, tx_lat_deg=there.lat_deg[-1], tx_lon_deg=there.lon_deg[-1])
        assert abs(ray.lat_deg[-1] - 40.0) * 111 < 1e-4
        assert abs(ray.lon_deg[-1] + 80.0) * 111 < 1e-4
        assert ray.group_path_km[-1] == pytest.approx(there.group_path_km[-1], abs=1e-4)
        assert ray.meta["apex_km"] == pytest.approx(there.meta["apex_km"], abs=1e-4)


@pytest.mark.parametrize("mode", WAVES)
def test_phase_path_and_angle(mode):
    """Phase path is the integral of n cos(alpha) ds, and tan(alpha) = |dn/dtheta| / n."""
    medium = Dipole()
    ray = trace_one(medium, 8e6, 40.0, 100.0, mode=mode, step_km=1.0, **AT)
    n, alpha = index_on(ray, medium), np.radians(ray.meta["ray_normal_angle_deg"])
    assert alpha.shape == ray.alt_km.shape
    assert alpha.max() > 0.01
    total = CubicSpline(ray.ray_length_km, n * np.cos(alpha)).integrate(0, ray.ray_length_km[-1])
    assert ray.phase_path_km[-1] == pytest.approx(total, abs=1e-4)
    m = medium.state(ray.lat_deg, ray.lon_deg, ray.alt_km)
    b = np.linalg.norm(m.b_t, axis=1)
    theta, d = np.arccos(np.einsum("ij,ij->i", m.b_t, ray.direction) / b), 1e-5
    x, y = X_HZ2 * m.ne_m3 / 64e12, Y_HZ * b / 8e6
    up, down = (np.sqrt(index_squared(mode, x, y, np.cos(theta + s * d) ** 2)) for s in (1, -1))
    np.testing.assert_allclose(np.tan(alpha), np.abs(up - down) / (2 * d) / n, atol=1e-6)


@pytest.mark.parametrize("mode", WAVES)
def test_thin_layer_and_target_height(mode):
    """A layer 60 m thick is not stepped over, and the vertical ray turns at X = 1 or 1 - Y."""
    thin = ParabolicLayer(peak_ne_m3=1e12, peak_km=110.0, half_thickness_km=0.03, b_enu_t=FIELD)
    f = 5e6
    turn = 1.0 if mode is Mode.O else 1 - Y_HZ * np.linalg.norm(FIELD) / f
    top = 110 - 0.03 * np.sqrt(1 - turn * f**2 / (X_HZ2 * 1e12))
    rays = trace(thin, f, [5.0, 30.0, 60.0, 90.0], 45.0, mode=mode, **AT)
    assert all(r.landed for r in rays)
    assert rays[-1].meta["apex_km"] == pytest.approx(top, abs=1e-7)
    up = trace_one(layer(), f, 70.0, 45.0, mode=mode, stop_alt_km=200.0, **AT)
    assert up.status is RayStatus.TARGET_HEIGHT
    assert up.alt_km[-1] == pytest.approx(200.0, abs=1e-7)
    assert trace_one(layer(), 20e6, 80.0, 45.0, mode=mode, **AT).status is RayStatus.PENETRATED


def test_o_wave_along_the_field_ends_where_it_meets_the_z_mode():
    ray = trace_one(layer((0.0, 0.0, -4e-5)), 5e6, 90.0, 0.0, mode=Mode.O, **AT)
    assert ray.status is RayStatus.FAILED
    assert "Z mode" in ray.meta["reason"]
    assert trace_one(layer((0.0, 0.0, -4e-5)), 5e6, 89.99, 0.0, mode=Mode.O, **AT).landed


def test_below_the_gyrofrequency():
    """O is reflected at X = 1 as always; X is refused."""
    ray = trace_one(layer(), 1e6, 90.0, 0.0, mode=Mode.O, **AT)
    assert X_HZ2 * density(ray.meta["apex_km"]) / 1e12 == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(InputError, match="gyrofrequency"):
        trace_one(layer(), 1e6, 90.0, 0.0, mode=Mode.X, **AT)


def test_transmitter_inside_the_plasma():
    """A ray sent back from a point of a path lands where the path began."""
    for mode in WAVES:
        up = trace_one(layer(), 8e6, 50.0, 30.0, mode=mode, stop_alt_km=190.0, **AT)
        d = -up.direction[-1]
        el, az = np.degrees(np.arcsin(d[2])), np.degrees(np.arctan2(d[0], d[1]))
        at = {"tx_lat_deg": up.lat_deg[-1], "tx_lon_deg": up.lon_deg[-1], "tx_alt_km": 190.0}
        down = trace_one(layer(), 8e6, el, az, mode=mode, **at)
        assert down.lat_deg[-1] == pytest.approx(40.0, abs=1e-6)
        with pytest.raises(InputError, match="no wave leaves"):
            trace_one(layer(), 4.4e6 if mode is Mode.O else 5e6, 90.0, 0.0, mode=mode, **(at | {"tx_alt_km": 215.0}))


def test_refusals():
    with pytest.raises(InputError, match="magnetic field"):
        trace_one(layer(None), 5e6, 50.0, 0.0, mode=Mode.O, **AT)
    with pytest.raises(InputError, match="without a magnetic field"):
        trace_one(layer((0.0, np.nan, 0.0)), 5e6, 50.0, 0.0, mode=Mode.O, **AT)
    with pytest.raises(InputError, match="isotropic rays are in"):
        trace_one(layer(), 5e6, 50.0, 0.0, mode=Mode.ISOTROPIC, **AT)
    with pytest.raises(InputError, match="one elevation"):
        trace_one(layer(), 5e6, [50.0, 60.0], 0.0, mode=Mode.O, **AT)


FAN = {"min_elevation_deg": 34.5, "max_elevation_deg": 35.5}


@pytest.mark.parametrize(
    ("mode", "fan"), [(Mode.O, FAN), (Mode.X, FAN), *(pytest.param(m, {}, marks=pytest.mark.slow) for m in WAVES)]
)
def test_homing_finds_a_launched_ray(mode, fan):
    ray = trace_one(layer(), 8e6, 35.0, 60.0, mode=mode, **AT)
    found = home(layer(), 8e6, **AT, rx_lat_deg=ray.lat_deg[-1], rx_lon_deg=ray.lon_deg[-1], mode=mode, **fan)
    same = [h for h in found if abs(h.elevation_deg - 35) < 1e-3 and abs(h.azimuth_deg - 60) < 1e-3]
    assert len(same) == 1
    assert same[0].ray.mode is mode
    assert same[0].miss_km < 0.01


@pytest.mark.parametrize("mode", WAVES)
def test_many_frequencies_together_are_the_rays_of_each_alone(mode):
    freqs, elevations = [6e6, 11e6, 6e6, 15e6], [20.0, 35.0, 80.0, 60.0]
    for f, el, ray in zip(freqs, elevations, trace_many(Dipole(), freqs, elevations, 50.0, mode=mode, **AT), strict=True):
        alone = trace_one(Dipole(), f, el, 50.0, mode=mode, **AT)
        assert (ray.freq_hz, ray.mode, ray.status) == (f, mode, alone.status)
        for name in ("lat_deg", "lon_deg", "alt_km", "group_path_km", "phase_path_km"):
            np.testing.assert_allclose(getattr(ray, name)[-1], getattr(alone, name)[-1], rtol=1e-9, atol=1e-9)


def test_a_fan_of_many_frequencies_ends_where_it_is_told_to():
    far, up = trace_many(layer(), [10e6, 16e6], [5.0, 80.0], 90.0, mode=Mode.O, max_ground_km=500.0, stop_alt_km=700.0, **AT)
    assert far.status is RayStatus.MAX_LENGTH
    assert 500.0 <= np.radians(far.lon_deg[-1] + 80.0) * np.cos(np.radians(40.0)) * RE_KM < 520.0
    assert up.status is RayStatus.TARGET_HEIGHT


@pytest.mark.parametrize("mode", WAVES)
def test_rays_from_many_places_are_those_from_each_alone(mode):
    """Also over the date line, and with a limit on the distance from each ray's own place."""
    lats, lons, freqs = [40.0, -10.0, 60.0, 0.0], [170.0, -175.0, 20.0, 90.0], [8e6, 11e6, 8e6, 10e6]
    limits = {"max_ground_km": 900.0}
    rays = trace_many(Dipole(), freqs, 30.0, [90.0, 270.0, 0.0, 45.0], mode=mode, tx_lat_deg=lats, tx_lon_deg=lons, **limits)
    for f, az, lat, lon, ray in zip(freqs, [90.0, 270.0, 0.0, 45.0], lats, lons, rays, strict=True):
        place = {"tx_lat_deg": lat, "tx_lon_deg": lon}
        alone = trace_many(Dipole(), f, 30.0, az, mode=mode, **place, **limits)[0]
        assert (ray.freq_hz, ray.status) == (f, alone.status)
        assert {k: ray.meta[k] for k in place} == place
        # the points in between slide along the ray by some 1e-8 km, as rounding changes the lengths of the steps
        for name in ("lat_deg", "lon_deg", "alt_km", "group_path_km", "phase_path_km") if ray.landed else ():
            np.testing.assert_allclose(getattr(ray, name)[-1], getattr(alone, name)[-1], rtol=1e-9, atol=1e-9)
        assert np.abs(ray.lon_deg - lon).max() < 180.0
    assert sum(ray.landed for ray in rays) >= 2


def test_many_frequencies_refuse_bad_arguments():
    assert trace_many(layer(), [], [], 0.0, mode=Mode.O, **AT) == []
    for freqs, elevations, options, message in (
        ([1e7, -1.0], 30.0, {}, "freq_hz must be positive"),
        ([1e7, 1e7], [1.0, 2.0, 3.0], {}, "do not broadcast"),
        (1e7, 30.0, {"max_ground_km": -1.0}, "max_ground_km must be positive"),
    ):
        with pytest.raises(InputError, match=message):
            trace_many(layer(), freqs, elevations, 0.0, mode=Mode.O, **options, **AT)
