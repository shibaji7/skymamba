# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption along rays of the O and X waves: against phase paths, complex phase integrals and oblique full waves."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.optimize import brentq

from skymamba.absorption import absorption_along_ray, vertical_absorption
from skymamba.absorption._turning import oblique_leak
from skymamba.contracts import Mode
from skymamba.errors import AccuracyWarning, InputError, MissingInputError
from skymamba.fullwave.layers1d import reflection_transmission_magnetised
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace import ray3d
from skymamba.raytrace.magnetoionic import trace_one

from .absorption_cases import C_KM_S, DRegion, Layer, basis, db_per_km, density, field_at_dip, gyro_hz

F, B = 3e6, 5e-5
Y = gyro_hz(B) / F
SITE = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
F2 = ChapmanLayer(peak_ne_m3=9e11, peak_km=300.0, scale_km=50.0, b_enu_t=(1e-5, 2e-5, -4.4e-5), nu_hz=1e3)


@dataclass(frozen=True)
class Scaled:
    """F2 with a dipole field and nu falling with height; density and field are larger by the factor 1 + share nu/omega.

    Collisions change X and Y by the factor 1/(1 - iZ), so that to first order they are such a change with share = i.
    """

    freq_hz: float
    share: float = 0.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = F2.state(lat_deg, lon_deg, alt_km, time_s)
        lat, alt = (np.broadcast_to(v, s.ne_m3.shape) for v in (np.radians(lat_deg), alt_km))
        z = 1e3 / (2 * np.pi * self.freq_hz) * np.exp((150.0 - alt) / 60.0)
        more, strength = 1.0 + self.share * z, 3.1e-5 * (6371.0 / (6371.0 + alt)) ** 3
        grad = s.grad_ne_m3_km * more[..., None]
        grad[..., 2] -= self.share * z / 60.0 * s.ne_m3
        b = np.stack([np.zeros(z.shape), strength * np.cos(lat), -2 * strength * np.sin(lat)], axis=-1)
        return replace(s, ne_m3=s.ne_m3 * more, grad_ne_m3_km=grad, b_t=b * more[..., None], nu_hz=2 * np.pi * self.freq_hz * z)


@pytest.mark.parametrize("mode", ["O", "X"])
@pytest.mark.parametrize(("elevation", "azimuth"), [(20.0, 50.0), (60.0, 0.0), (80.0, 200.0)])
def test_loss_is_the_change_of_the_phase_path_between_fixed_ends(mode, elevation, azimuth):
    """Fermat: a small change of the medium changes the phase path as if the ray stayed where it is."""
    f = 8e6
    start = {"mode": Mode(mode), "tx_lat_deg": 40.0, "tx_lon_deg": -80.0, "step_km": 5.0, "tol": 1e-6}
    ray = trace_one(Scaled(f), f, elevation, azimuth, **start)

    def end(r):
        axes = basis(r.lat_deg[-1], r.lon_deg[-1])
        return 6371.0 * axes[2], r.direction[-1] @ axes

    place, way = end(ray)
    paths = []
    for share in (0.5, -0.5):
        r = trace_one(Scaled(f, share), f, elevation, azimuth, **start)
        there, arrival = end(r)
        paths.append(r.phase_path_km[-1] - 0.5 * (way + arrival) @ (there - place))
    expected = db_per_km(f, paths[0] - paths[1])
    assert absorption_along_ray(Scaled(f), ray).total_db == pytest.approx(expected, rel=1e-5)


def phase_integral_db(m, elevation, mode):
    """Two-way loss of a wave across the field, where the index does not depend on the direction in the plane of the ray."""
    u, y2 = 1 - 1j * m.z, Y**2 if mode == "X" else 0.0

    def square(h, u=u):
        v = (h - m.peak_km) / m.scale_km
        x = np.exp(0.5 * (1 - v - np.exp(-v))) / m.share
        return 1 - x * (u - x) / (u * (u - x) - y2) - (np.cos(np.radians(elevation)) * 6371 / (6371 + h)) ** 2

    heights = np.arange(200.0, 300.0, 0.01)
    k = int(np.argmax(square(heights, 1.0) <= 0))
    zero = complex(brentq(lambda h: square(h, 1.0), heights[k - 1], heights[k]))
    for _ in range(60):
        zero -= square(zero) / ((square(zero + 1e-6) - square(zero - 1e-6)) / 2e-6)
    base = m.peak_km - 6 * m.scale_km
    a, w = np.polynomial.legendre.leggauss(400)
    t = 0.5 * (a + 1)
    q = np.sqrt(square(zero - (zero - base) * t**2))
    return 2 * db_per_km(m.freq_hz, (np.where(q.real < 0, -q, q) * t * w * (zero - base)).sum().imag)


@pytest.mark.parametrize(("mode", "factor"), [("O", 1.1), ("X", 16.0)])
@pytest.mark.parametrize("elevation", [87.0, 60.0, 30.0])
@pytest.mark.parametrize("z", [1e-3, 1e-2])
def test_loss_across_the_field_is_that_of_the_phase_integral(mode, factor, elevation, z):
    """The error is of the second order in the collisions, with a larger factor for X close to the gyrofrequency."""
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=z, b_enu_t=(0.0, B, 0.0))
    ray = trace_one(m, F, elevation, 90.0, mode=Mode(mode), step_km=1.0, **SITE)
    assert absorption_along_ray(m, ray).total_db == pytest.approx(phase_integral_db(m, elevation, mode), rel=factor * z**2 + 1e-6)


@pytest.mark.parametrize("mode", [Mode.O, Mode.X])
@pytest.mark.parametrize("dip", [20.0, 70.0])
def test_a_ray_straight_up_has_the_loss_of_the_vertical_integral(mode, dip):
    """The O and X rays leave the vertical here, and their wave normals do not."""
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=1e-3, b_enu_t=field_at_dip(dip))
    ray = trace_one(m, F, 90.0, 0.0, mode=mode, step_km=1.0, **SITE)
    echo = vertical_absorption(m, [F], mode=mode, two_way=True, lat_deg=0.0, lon_deg=0.0)
    assert absorption_along_ray(m, ray).total_db == pytest.approx(echo.total_db[0], rel=2e-5)


def test_sen_wyller_in_the_d_region():
    m = DRegion(b_enu_t=field_at_dip(60.0), top_km=85.0)
    ray = trace_one(m, F, 90.0, 0.0, mode=Mode.X, step_km=1.0, **SITE)
    up = vertical_absorption(m, [F], mode=Mode.X, model="sen_wyller", top_km=80.0, lat_deg=0.0, lon_deg=0.0).total_db[0]
    a = absorption_along_ray(m, ray, model="sen_wyller")
    assert np.interp(80.0, ray.alt_km, a.cumulative_db) == pytest.approx(up, rel=2e-3)  # straight lines between the points


def test_without_a_field_it_is_the_isotropic_ray():
    weak = replace(F2, b_enu_t=(0.0, 0.0, 1e-13))
    start = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
    expected = absorption_along_ray(F2, ray3d.trace_one(F2, 8e6, 45.0, 30.0, **start)).total_db
    for mode in (Mode.O, Mode.X):
        ray = trace_one(weak, 8e6, 45.0, 30.0, mode=mode, **start)
        assert absorption_along_ray(weak, ray).total_db == pytest.approx(expected, rel=1e-7)


def test_index_that_is_not_in_the_ray_comes_from_the_medium():
    ray = trace_one(F2, 8e6, 60.0, 30.0, mode=Mode.X, **SITE)
    bare = replace(ray, meta={})
    assert absorption_along_ray(F2, bare).total_db == pytest.approx(absorption_along_ray(F2, ray).total_db, rel=1e-8)


def test_refusals():
    ray = trace_one(F2, 8e6, 60.0, 30.0, mode=Mode.O, **SITE)
    for other in (Mode.X, Mode.ISOTROPIC):
        with pytest.raises(InputError, match="the loss of that wave only"):
            absorption_along_ray(F2, ray, mode=other)
    with pytest.raises(MissingInputError, match="b_t"):
        absorption_along_ray(replace(F2, b_enu_t=None), ray)
    with pytest.raises(MissingInputError, match="nu_hz"):
        absorption_along_ray(replace(F2, nu_hz=None), ray)


# ---------------------------------------------------------------- full waves at oblique incidence


def polarisations(b_enu_t, incidence, azimuth, *, up):
    """O and X in thin plasma as (perpendicular, parallel) amplitudes: from the dielectric tensor, O with the larger index."""
    a, s, c = np.radians(azimuth), np.sin(np.radians(incidence)), np.cos(np.radians(incidence))
    along, z = np.array([np.sin(a), np.cos(a), 0.0]), np.array([0.0, 0.0, 1.0])
    b = np.array([along, np.cross(z, along), z]) @ b_enu_t / np.linalg.norm(b_enu_t)
    cross = np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    axes = np.array([[0.0, 1.0, 0.0], [c if up else -c, 0.0, -s]])
    y = gyro_hz(np.linalg.norm(b_enu_t)) / F
    return np.linalg.eigh(-axes @ np.linalg.inv(np.eye(3) + 1j * y * cross) @ axes.T)[1][:, ::-1]


def echoes(z_km, x, nu, b_enu_t, incidence, azimuth):
    """Amplitudes of the O and X echoes (rows) of O and X waves (columns)."""
    r = reflection_transmission_magnetised(
        z_km * 1e3, density(F) * x, F, b_enu_t=b_enu_t, incidence_deg=incidence, azimuth_deg=azimuth, nu_hz=nu
    ).reflection
    down, up = (polarisations(np.array(b_enu_t), incidence, azimuth, up=u) for u in (False, True))
    return down.conj().T @ r @ up


@pytest.mark.slow
@pytest.mark.parametrize(("dip", "incidence", "azimuth"), [(60.0, 30.0, 60.0), (60.0, 30.0, 180.0), (20.0, 15.0, 90.0)])
def test_oblique_echoes_have_the_loss_of_the_full_wave(dip, incidence, azimuth):
    """The layer lies 28 km above the ground, so that the Earth is almost flat. What is left is mostly its curvature."""
    m = Layer(freq_hz=F, scale_km=5.0, peak_km=28.0, z=2e-3, b_enu_t=field_at_dip(dip))
    z = np.arange(0.0, 27.75, 0.01)
    r = echoes(z, m.x(z), np.full(z.size, 2 * np.pi * F * m.z), m.b_enu_t, incidence, azimuth)
    # the same horizontal wave number as over flat ground, at the height where most is lost
    elevation = np.degrees(np.arccos(np.sin(np.radians(incidence)) * (6371 + 21.5) / 6371))
    for i, mode in enumerate((Mode.O, Mode.X)):
        ray = trace_one(m, F, elevation, azimuth, mode=mode, step_km=0.5, **SITE)
        assert absorption_along_ray(m, ray).total_db == pytest.approx(-20 * np.log10(abs(r[i, i])), rel=1.5e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dip", "incidence", "azimuth"),
    [(78.0, 0.0, 0.0), (78.0, 3.37, 180.0), (78.0, 6.73, 0.0), (78.0, 10.1, 180.0), (85.0, 1.97, 90.0), (85.0, 4.51, 0.0)],
)
def test_oblique_o_waves_leak_into_the_z_mode_as_in_the_full_wave(dip, incidence, azimuth):
    """X rises to a plateau where the Z wave is absorbed. At 6.73 degrees the wave normal reaches the field, and nothing comes back."""
    scale, half = 5.0, 0.5 * (1 + 0.6 * Y)
    width = scale * half * (1 - (1 / half - 1) ** 2)  # slope 1/scale at X = 1
    z = np.arange(-6 * width, 8 * width, 0.02)
    u = np.clip((z / width - 2.5) / 4.0, 0.0, 1.0)
    nu = 2 * np.pi * F * (1e-9 + 0.3 * u * u * (3 - 2 * u))
    b = np.array(field_at_dip(dip))
    kept = abs(echoes(z, half * (1 + np.tanh(z / width)), nu, b, incidence, azimuth)[0, 0]) ** 2
    s, a = np.sin(np.radians(incidence)), np.radians(azimuth)
    level = s * np.array([np.sin(a), np.cos(a), 0.0])
    leak = oblique_leak(Y * b / B, np.array([0.0, 0.0, 1.0]), level, 2 * np.pi * F / C_KM_S * scale)
    assert (1 - leak) ** 2 == pytest.approx(kept, abs=6e-3)


def test_no_leak_without_a_field():
    assert oblique_leak(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3), 100.0) == 0.0


def test_an_o_ray_that_reaches_the_field_direction_has_no_loss_after_its_top():
    dip = 60.0
    m = Layer(freq_hz=F, scale_km=5.0, peak_km=28.0, z=2e-3, b_enu_t=field_at_dip(dip))
    critical = np.sqrt(Y / (1 + Y)) * np.cos(np.radians(dip))
    ray = trace_one(m, F, float(np.degrees(np.arccos(critical))) - 0.3, 180.0, mode=Mode.O, step_km=0.5, **SITE)
    with pytest.warns(AccuracyWarning, match="Z mode: no absorption"):
        a = absorption_along_ray(m, ray)
    top = ray.alt_km.argmax()
    assert np.isnan(a.total_db) and np.isfinite(a.cumulative_db[: top - 2]).all()
