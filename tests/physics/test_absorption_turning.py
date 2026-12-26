# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The loss of a reflected wave against full-wave solutions written in ``absorption_cases.py``."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from skymamba.absorption import absorption_along_ray, absorption_map, vertical_absorption
from skymamba.absorption._turning import beyond_reflection, window_transmission
from skymamba.contracts import Mode
from skymamba.errors import AccuracyWarning
from skymamba.parameters import load_parameters

from .absorption_cases import Layer, coupled_reflection, db_per_km, echo_loss_db, field_at_dip, gyro_hz, trace

F, B = 3e6, 5e-5
Y = gyro_hz(B) / F
SITE = {"lat_deg": 0.0, "lon_deg": 0.0}


def echo(m, mode=Mode.ISOTROPIC):
    return vertical_absorption(m, [m.freq_hz], mode=mode, two_way=True, **SITE)


@pytest.mark.parametrize(
    ("scale", "share", "z", "tolerance"),
    [
        (2.0, 0.5, 1e-3, 2e-5),
        (2.0, 0.5, 3e-2, 2e-5),
        (2.0, 0.9, 1e-3, 2e-4),
        (2.0, 0.9, 1e-2, 2e-4),
        # the layer is 5 to 10 wavelengths thick: what is left is the error of the ray picture, not of the integral
        (0.5, 0.5, 1e-3, 3e-4),
        (0.5, 0.5, 1e-1, 3e-4),
        (0.5, 0.9, 1e-2, 2e-3),
        (0.5, 0.9, 1e-1, 2e-3),
    ],
)
def test_isotropic_echo(scale, share, z, tolerance):
    m = Layer(freq_hz=F, scale_km=scale, share=share, z=z)
    turn = brentq(lambda h: m.x(h) - 1, 100, 120)
    top = min(120.0, turn + 14 * (scale / (2 * np.pi * F / 299792.458) ** 2) ** (1 / 3))
    wave = echo_loss_db(lambda h: 1 - m.x(h) / (1 - 1j * z), F, m.base_km, top)
    a = echo(m)
    assert a.total_db[0] == pytest.approx(wave, rel=tolerance)
    assert 0 < a.beyond_reflection_db[0] < a.deviative_db[0]
    assert a.deviative_db[0] + a.non_deviative_db[0] == pytest.approx(a.total_db[0], rel=1e-14)


@pytest.mark.parametrize("z", [1e-3, 1e-2])
def test_x_echo_with_the_field_across_the_wave_normal(z):
    """E stays across the field, so that the wave equation is scalar. The index has a pole not far above the reflection."""
    m = Layer(freq_hz=F, z=z, b_enu_t=field_at_dip(0.0))
    turn, pole = (brentq(lambda h, v=v: m.x(h) - v, 100, 120) for v in (1 - Y, 1 - Y**2))
    u = 1 - 1j * z
    wave = echo_loss_db(lambda h: 1 - m.x(h) / (u - Y**2 / (u - m.x(h))), F, m.base_km, turn + 0.8 * (pole - turn))
    assert echo(m, Mode.X).total_db[0] == pytest.approx(wave, rel=3e-4)


@pytest.mark.parametrize(("dip", "z"), [(20.0, 2e-3), (70.0, 2e-3), (70.0, 6e-3)])
def test_o_and_x_echoes_in_an_oblique_field(dip, z):
    m = Layer(freq_hz=F, scale_km=5.0, z=z, b_enu_t=field_at_dip(dip))
    r = coupled_reflection(m.x, F, Y, z, dip, m.base_km, 119.0)
    for i, mode in enumerate((Mode.O, Mode.X)):
        assert echo(m, mode).total_db[0] == pytest.approx(-20 * np.log10(abs(r[i, i])), rel=5e-4)


@pytest.mark.parametrize(("b_over_f", "scale_km", "angle"), [(0.466, 5.0, 5.0), (0.466, 5.0, 12.0), (0.2, 5.0, 8.0)])
def test_leak_into_the_z_mode(b_over_f, scale_km, angle):
    """X rises to a plateau between 1 and 1 + Y, where the Z wave goes on for ever: the O echo has (1 - T)^2 of the power."""
    half = 0.5 * (1 + 0.6 * b_over_f)
    width = scale_km * half * (1 - (1 / half - 1) ** 2)  # slope 1/scale at X = 1
    r = coupled_reflection(
        lambda h: half * (1 + np.tanh((h - 100) / width)), F, b_over_f, 1e-9, 90 - angle, 100 - 7 * width, 100 + 9 * width
    )
    phase = 2 * np.pi * F / 299792.458 * scale_km
    t = window_transmission(np.array([b_over_f]), np.array([angle]), np.array([phase]))[0]
    assert (1 - t) ** 2 == pytest.approx(abs(r[0, 0]) ** 2, abs=2.5e-3)


@pytest.mark.parametrize(("dip", "scale"), [(74.0, 4.9), (78.0, 4.7), (78.0, 4.9)])
def test_small_leak_is_reported_with_its_size(dip, scale):
    """The Z wave comes back with some phase: the echo is weaker by 0 to -20 log10(1 - 2 T) dB."""
    m = Layer(freq_hz=F, scale_km=scale, z=5e-4, b_enu_t=field_at_dip(dip))
    with pytest.warns(AccuracyWarning, match="weaker by up to") as w:
        a = echo(m, Mode.O)
    limit = float(str(w[0].message).split()[-2])
    wave = -20 * np.log10(abs(coupled_reflection(m.x, F, Y, m.z, dip, m.base_km, 119.2)[0, 0]))
    assert -1e-3 < wave - a.total_db[0] < 1.02 * limit


@pytest.mark.parametrize("dip", [85.0, 88.0])
def test_o_wave_that_leaks_into_the_z_mode_has_no_ray_value(dip):
    m = Layer(freq_hz=F, scale_km=10.0, z=5e-4, b_enu_t=field_at_dip(dip))
    with pytest.warns(AccuracyWarning, match="Z mode"):
        a = echo(m, Mode.O)
    assert np.isnan(a.total_db[0]) and np.isfinite(a.reflection_km[0])
    assert np.isfinite(echo(m, Mode.X).total_db[0])


def phase_integral_db(m, elevation):
    """Two-way loss on the sphere: Im of the integral of sqrt(n^2 - (cos(elevation) R/r)^2), from the ground to its complex zero."""
    u = 1 - 1j * m.z

    def square(h):
        c = np.exp(0.5 * (1 - (h - m.peak_km) / m.scale_km - np.exp(-(h - m.peak_km) / m.scale_km))) / m.share
        return 1 - c / u - (np.cos(np.radians(elevation)) * 6371 / (6371 + h)) ** 2

    zero = complex(brentq(lambda h: 1 - m.x(h) - (np.cos(np.radians(elevation)) * 6371 / (6371 + h)) ** 2, 200, m.peak_km))
    for _ in range(50):
        zero -= square(zero) / ((square(zero + 1e-6) - square(zero - 1e-6)) / 2e-6)
    base = m.peak_km - 6 * m.scale_km
    x, w = np.polynomial.legendre.leggauss(300)
    t = 0.5 * (x + 1)
    q = np.sqrt(square(zero - (zero - base) * t**2))
    return 2 * db_per_km(m.freq_hz, (np.where(q.real < 0, -q, q) * t * w * (zero - base)).sum().imag)


@pytest.mark.parametrize("z", [1e-3, 1e-2, 3e-2, 1e-1])
@pytest.mark.parametrize("elevation", [90.0, 89.0, 87.0, 80.0, 60.0, 45.0, 30.0])
def test_steep_rays_have_the_loss_of_the_phase_integral(elevation, z):
    """The error is of the second order in Z, from the vertical to oblique incidence."""
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=z)
    a = absorption_along_ray(m, trace(m, F, elevation, step_km=1.0))
    assert a.total_db == pytest.approx(phase_integral_db(m, elevation), rel=z**2 + 1e-5)
    assert a.meta["beyond_reflection_db"] > 0


@pytest.mark.parametrize(("dip", "z"), [(20.0, 1e-3), (20.0, 1e-2), (70.0, 1e-3)])
def test_vertical_ray_of_the_o_mode(dip, z):
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=z, b_enu_t=field_at_dip(dip))
    expected = echo(m, Mode.O)
    a = absorption_along_ray(m, trace(m, F, 90.0, step_km=1.0), mode=Mode.O)
    ratio = z / (0.5 * Y * np.cos(np.radians(dip)) ** 2 / np.sin(np.radians(dip)))  # nu / nu_c
    assert a.total_db == pytest.approx(expected.total_db[0], rel=ratio**2 + 1e-5)


def test_map_carries_the_whole_echo():
    m = Layer(freq_hz=F, z=1e-2)
    a, one = absorption_map(m, F, 0.0, 0.0, mode=Mode.ISOTROPIC, two_way=True), echo(m)
    assert a.total_db[0, 0, 0] == one.total_db[0] and a.beyond_reflection_db[0, 0, 0] == one.beyond_reflection_db[0]


def test_ray_in_a_steep_field():
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=5e-4, b_enu_t=field_at_dip(85.0))
    ray = trace(m, F, 90.0)
    with pytest.warns(AccuracyWarning, match="Z mode: no absorption"):
        a = absorption_along_ray(m, ray, mode=Mode.O)
    top = ray.alt_km.argmax()
    assert np.isnan(a.total_db) and np.isfinite(a.cumulative_db[: top - 1]).all() and np.isnan(a.cumulative_db[top + 1 :]).all()
    with pytest.warns(AccuracyWarning, match="weaker by up to"):
        absorption_along_ray(replace(m, b_enu_t=field_at_dip(81.0)), ray, mode=Mode.O)
    # an oblique ray does not come near X = 1
    assert np.isfinite(absorption_along_ray(m, trace(m, F, 45.0), mode=Mode.O).total_db)


def test_x_wave_that_almost_turns_on_a_ray():
    m = Layer(freq_hz=F, scale_km=10.0, peak_km=300.0, z=3e-2, b_enu_t=field_at_dip(0.0))
    for elevation, warns in ((42.0, True), (25.0, False)):
        ray = trace(m, F, elevation, azimuth_deg=90.0)  # across the field
        if warns:
            with pytest.warns(AccuracyWarning, match="almost turns"):
                a = absorption_along_ray(m, ray, mode=Mode.X)
        else:
            a = absorption_along_ray(m, ray, mode=Mode.X)
        assert (a.meta["turning_error_db"] > 0.01 * a.total_db) == warns


def test_continuation_at_the_top_of_the_medium_and_without_collisions():
    length, u = 10.0, 1 - 1e-2j
    exact = -(2 * u * length / 3 * (1 - 1 / u) ** 1.5).imag
    for top in (1e3, length):
        value, error = beyond_reflection(lambda h, top=top: np.where(h > top, np.nan, 1 - h / length / u), np.array([length]))
        assert value[0] == pytest.approx(exact, rel=1e-9) and error[0] < 1e-9 * exact
    assert beyond_reflection(lambda h: 1 - h / length + 0j, np.array([length]))[0][0] == 0


def test_continuation_that_fails_gives_no_number():
    strict = load_parameters(overrides={"turning_point.max_beyond_error": 1e-15})
    m = Layer(freq_hz=F, scale_km=0.5, share=0.9, z=0.1)
    with pytest.warns(AccuracyWarning, match="could not be found"):
        a = vertical_absorption(m, [F], mode=Mode.ISOTROPIC, params=strict, **SITE)
    assert np.isnan(a.total_db[0]) and np.isnan(a.deviative_db[0])
