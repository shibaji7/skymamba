# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical absorption against closed forms: slab, linear and parabolic layers, exponential D region."""

from dataclasses import replace

import numpy as np
import pytest

from skymamba.absorption import vertical_absorption
from skymamba.contracts import Mode, ThinLayer
from skymamba.errors import AccuracyWarning, InputError, MissingInputError, ValidityWarning
from skymamba.ionosphere.analytic import EpsteinLayer, ParabolicLayer, UniformMedium
from skymamba.parameters import load_parameters

from .absorption_cases import DRegion, LinearLayer, db_per_km, density, gyro_hz, index

SITE = {"lat_deg": 10.0, "lon_deg": 20.0}
ISO = {**SITE, "mode": Mode.ISOTROPIC}
FIELDS = [(0.0, 2e-5, -4.5e-5), (1e-5, 3e-5, 0.0), (0.0, 0.0, 5e-5), (-1e-5, 2e-5, 3e-5)]


@pytest.mark.parametrize("b", FIELDS)
@pytest.mark.parametrize("mode", ["isotropic", "O", "X"])
def test_uniform_slab(mode, b):
    f, ne, nu = np.array([4e6, 9e6]), 5e10, 3e6
    strength = np.linalg.norm(b)
    theta = np.degrees(np.arccos(b[2] / strength))
    a = vertical_absorption(UniformMedium(ne_m3=ne, nu_hz=nu, b_enu_t=b), f, mode=Mode(mode), top_km=120.0, **SITE)
    expected = [120.0 * db_per_km(k, index(k, ne, nu, strength, theta, mode).imag) for k in f]
    assert np.allclose(a.total_db, expected, rtol=1e-12)
    assert np.isnan(a.reflection_km).all() and (a.beyond_reflection_db == 0).all()


@pytest.mark.parametrize("nu", [1e2, 1e4, 1e6, 3e7])
def test_linear_layer_exact(nu):
    """n^2 = 1 - s/(L U), U = 1 - iZ: the integral from s = 0 to L is (2 U L/3)(1 - (1 - 1/U)^(3/2)), for any Z."""
    f, base, slope = 5e6, 100.0, 1e10
    length = density(f) / slope
    u = 1 - 1j * nu / (2 * np.pi * f)
    exact = 2 * u * length / 3 * (1 - (1 - 1 / u) ** 1.5)
    a = vertical_absorption(LinearLayer(nu_hz=nu, base_km=base, slope_m3_km=slope), [f], **ISO)
    assert a.reflection_km[0] == pytest.approx(base + length, abs=1e-9)
    assert a.total_db[0] - a.beyond_reflection_db[0] == pytest.approx(db_per_km(f, exact.imag), rel=1e-6)
    # to the complex height where n = 0 the phase integral is 2 U L/3
    assert a.total_db[0] == pytest.approx(db_per_km(f, (2 * u * length / 3).imag), rel=2e-6)


def test_the_part_beyond_is_the_root_of_half_z():
    f, z = 3e6, 2e-3
    a = vertical_absorption(LinearLayer(nu_hz=z * 2 * np.pi * f), [f], **ISO)
    assert a.beyond_reflection_db[0] / a.total_db[0] == pytest.approx(np.sqrt(z / 2), rel=0.04)


@pytest.mark.parametrize("ratio", [0.3, 0.7, 0.95, 0.999])
def test_parabolic_layer_group_minus_phase_path(ratio):
    """First order in Z: nu/(2c) (P' - P), from the height integrals of 1/n and n below a parabolic layer."""
    fc, ym, nu = 8e6, 100.0, 1e2
    f = ratio * fc
    log = np.log((1 + ratio) / (1 - ratio))
    group = 0.5 * ym * ratio * log
    phase = 0.5 * ym * (1 - (1 - ratio**2) / (2 * ratio) * log)
    first = 8.685889638 * nu / (2 * 299792.458) * (group - phase)
    a = vertical_absorption(ParabolicLayer(nu_hz=nu, peak_ne_m3=density(fc)), [f], **ISO)
    assert a.total_db[0] == pytest.approx(first, rel=2e-6)


@pytest.mark.parametrize(("mode", "sign"), [("isotropic", 0), ("O", 1), ("X", -1)])
def test_exponential_d_region(mode, sign):
    """Density up and collisions down with the same scale, field along the vertical: the integral of X Z/(Z^2 + q^2) is a logarithm."""
    f, top, b, a_km = 6e6, 95.0, 5e-5, 0.15
    m = DRegion(n0_m3=1e-3, beta_km=a_km, nu_scale_km=1 / a_km, b_enu_t=(0.0, 0.0, b))
    w, q = 2 * np.pi * f, 1 + sign * gyro_hz(b) / f
    z0, z1 = m.nu0_hz / w, m.nu0_hz * np.exp(-a_km * top) / w
    primitive = [np.log(z) - 0.5 * np.log(z * z + q * q) for z in (z0, z1)]
    x0 = m.n0_m3 / density(f)
    expected = db_per_km(f, 0.5 * x0 * z0 / (a_km * q * q) * (primitive[0] - primitive[1]))
    a = vertical_absorption(m, [f], mode=Mode(mode), top_km=top, **SITE)
    assert a.total_db[0] == pytest.approx(expected, rel=1e-6)
    assert a.deviative_db[0] == 0.0


def test_thin_absorbing_layer_is_seen():
    """The loss of a sech^2 layer of scale 0.1 km in thin plasma: its density adds up to 2 x scale x peak."""
    f, nu, x0 = 1e7, 1e6, 1e-5
    z = nu / (2 * np.pi * f)
    for peak in (95.0, 95.33, 95.5, 95.71):
        m = EpsteinLayer(nu_hz=nu, peak_ne_m3=x0 * density(f), peak_km=peak, scale_km=0.1)
        a = vertical_absorption(m, [f], top_km=300.0, **ISO)
        assert a.total_db[0] == pytest.approx(db_per_km(f, 0.5 * x0 * z / (1 + z * z) * 0.2), rel=2e-5)


def test_reflection_heights_of_the_modes():
    fb, f, slope = gyro_hz(5e-5), 5e6, 1e10
    m = LinearLayer(nu_hz=1e3, slope_m3_km=slope, b_enu_t=(0.0, 3e-5, 4e-5))
    o, x = (vertical_absorption(m, [f], mode=k, **SITE).reflection_km[0] for k in (Mode.O, Mode.X))
    assert o == pytest.approx(100 + density(f) / slope, abs=1e-9)
    assert x == pytest.approx(100 + density(f) * (1 - fb / f) / slope, abs=1e-9)
    low = 0.6e6
    below = vertical_absorption(m, [low], mode=Mode.X, **SITE).reflection_km[0]
    assert below == pytest.approx(100 + density(low) * (1 + fb / low) / slope, abs=1e-9)
    along = LinearLayer(nu_hz=1e3, slope_m3_km=slope, b_enu_t=(0.0, 0.0, 5e-5))
    height = vertical_absorption(along, [f], mode=Mode.O, **SITE).reflection_km[0]
    assert height == pytest.approx(100 + density(f) * (1 + fb / f) / slope, abs=1e-9)


def test_x_loses_more_than_o_above_the_gyrofrequency():
    m = DRegion(n0_m3=1.0, b_enu_t=(0.0, 2e-5, -4.5e-5))
    f = np.array([2e6, 5e6, 1e7, 3e7])
    o, iso, x = (vertical_absorption(m, f, mode=k, top_km=90.0, **SITE).total_db for k in (Mode.O, Mode.ISOTROPIC, Mode.X))
    assert (o < iso).all() and (iso < x).all()


def test_two_way_and_parts():
    m = ParabolicLayer(nu_hz=3e3, b_enu_t=(0.0, 2e-5, -4e-5))
    one, two = (vertical_absorption(m, [3e6, 7e6], mode=Mode.O, two_way=t, **SITE) for t in (False, True))
    for name in ("total_db", "deviative_db", "non_deviative_db", "beyond_reflection_db"):
        assert (getattr(two, name) == 2 * getattr(one, name)).all()
    assert np.allclose(one.deviative_db + one.non_deviative_db, one.total_db, rtol=1e-15)
    assert (one.deviative_db > 0).all() and (one.non_deviative_db > 0).all()


def test_deviative_part_of_a_linear_layer():
    """n < 0.9 is the part above s/L = 1 - 0.81; first order in Z, up to n^2 = 0."""
    f, nu = 5e6, 1.0
    a = vertical_absorption(LinearLayer(nu_hz=nu), [f], **ISO)
    # integral of X/n from X to 1 is 2n - 2n^3/3; from 0 to 1 it is 4/3
    assert a.deviative_db[0] / a.total_db[0] == pytest.approx((2 * 0.9 - 2 * 0.9**3 / 3) / (4 / 3), rel=3e-4)
    all_of_it = vertical_absorption(
        LinearLayer(nu_hz=nu), [f], params=load_parameters(overrides={"absorption.deviative_n_max": 2.0}), **ISO
    )
    assert all_of_it.deviative_db[0] == all_of_it.total_db[0] == pytest.approx(a.total_db[0], rel=1e-6)


def test_no_echo_top_and_edges():
    m = ParabolicLayer(nu_hz=1e3, top_km=500.0)
    echo = vertical_absorption(m, [5e6, 2e7], **ISO)
    assert np.isfinite(echo.total_db[0]) and np.isnan(echo.total_db[1]) and np.isnan(echo.reflection_km[1])
    through = vertical_absorption(m, [5e6, 2e7], top_km=450.0, **ISO)
    assert through.total_db[0] == echo.total_db[0] and through.total_db[1] > 0
    assert np.isnan(vertical_absorption(m, [2e7], top_km=600.0, **ISO).total_db[0])
    assert vertical_absorption(m, [5e6], top_km=100.0, **ISO).total_db[0] == 0.0


def test_frequency_just_below_and_above_the_critical_one():
    """The peak lies between two scanned heights: 1 Hz decides."""
    fc = 8e6
    m = ParabolicLayer(nu_hz=1e3, peak_ne_m3=density(fc), peak_km=300.1)
    a = vertical_absorption(m, [fc - 1.0, fc + 1.0], **ISO)
    assert a.reflection_km[0] == pytest.approx(300.1 - 100 * np.sqrt(2 / fc), rel=1e-4)
    assert np.isnan(a.reflection_km[1])


def test_o_wave_that_goes_on_is_not_given():
    m = LinearLayer(nu_hz=1e5, b_enu_t=(0.0, 1e-7, 5e-5))
    with pytest.warns(AccuracyWarning, match="into the Z mode: no"):
        a = vertical_absorption(m, [5e6], mode=Mode.O, **SITE)
    assert np.isnan(a.total_db[0]) and np.isfinite(a.reflection_km[0])


def test_gyroresonance_is_refused():
    class Weaker(LinearLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            s = super().state(lat_deg, lon_deg, alt_km, time_s)
            s.b_t[...] *= np.exp(-np.asarray(alt_km) / 2000)[..., None]
            return s

    m = Weaker(nu_hz=1e3, slope_m3_km=1e6, b_enu_t=(0.0, 3e-5, 4e-5))
    with pytest.warns(ValidityWarning, match="gyroresonance"):
        a = vertical_absorption(m, [gyro_hz(5e-5) * np.exp(-0.1), 3e6], mode=Mode.X, top_km=400.0, **SITE)
    assert np.isnan(a.total_db[0]) and np.isnan(a.reflection_km[0]) and a.total_db[1] > 0


def test_unfinished_integral_is_reported():
    few = load_parameters(overrides={"absorption.max_halvings": 1})
    with pytest.warns(AccuracyWarning, match="rel_tol"):
        vertical_absorption(ParabolicLayer(nu_hz=1e3), [5e6], params=few, **ISO)


def test_bad_input():
    m = ParabolicLayer(nu_hz=1e3)
    with pytest.raises(MissingInputError, match="b_t"):
        vertical_absorption(m, [5e6], mode=Mode.O, **SITE)
    with pytest.raises(MissingInputError, match="nu_hz"):
        vertical_absorption(ParabolicLayer(), [5e6], **ISO)
    for bad in ([], [0.0], [[5e6]], [np.nan]):
        with pytest.raises(InputError, match="frequencies"):
            vertical_absorption(m, bad, **ISO)
    with pytest.raises(InputError, match="top_km"):
        vertical_absorption(m, [5e6], top_km=-1.0, **ISO)
    with pytest.raises(InputError, match="model"):
        vertical_absorption(m, [5e6], model="other", **ISO)
    with pytest.raises(ValueError, match="panel_km"):
        vertical_absorption(m, [5e6], params=load_parameters(overrides={"vertical_absorption.panel_km": 0.0}), **ISO)


def test_plasma_on_the_ground_infinite_rates_and_places_off_the_earth():
    dense = UniformMedium(ne_m3=1e13, nu_hz=1e3)
    a = vertical_absorption(dense, [5e6, 1e8], top_km=50.0, **ISO)
    assert np.isnan(a.total_db[0]) and a.reflection_km[0] == 0.0 and a.total_db[1] > 0
    with pytest.raises(InputError, match="infinite"):
        vertical_absorption(ParabolicLayer(nu_hz=np.inf), [5e6], **ISO)
    for bad in ({"lat_deg": np.nan}, {"lat_deg": 91.0}, {"lon_deg": np.inf}, {"time_s": np.nan}):
        with pytest.raises(InputError, match="must be"):
            vertical_absorption(ParabolicLayer(nu_hz=1e3), [5e6], **(ISO | bad))


class Undeclared(EpsteinLayer):
    """Without the far tails, which would tell the scan that a layer is near."""

    def thin_layers(self):
        return ()

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        return replace(s, ne_m3=np.where(np.abs(np.asarray(alt_km) - self.peak_km) > 10 * self.scale_km, 0.0, s.ne_m3))


class Declared(Undeclared):
    def thin_layers(self):
        return (ThinLayer(self.peak_km - 10 * self.scale_km, self.peak_km + 10 * self.scale_km, self.scale_km),)


@pytest.mark.parametrize("peak", [95.07, 95.41])
def test_declared_layer_of_two_metres(peak):
    """Without the declaration it lies between the points and its loss and its echo are missed."""
    f, nu, scale = 1e7, 1e6, 0.002
    z, x0 = nu / (2 * np.pi * f), 1e-5
    layer = {"nu_hz": nu, "peak_km": peak, "scale_km": scale}
    tight = load_parameters(overrides={"absorption.abs_tol_db": 1e-14})
    a = vertical_absorption(Declared(peak_ne_m3=x0 * density(f), **layer), [f], top_km=300.0, params=tight, **ISO)
    assert a.total_db[0] == pytest.approx(db_per_km(f, 0.5 * x0 * z / (1 + z * z) * 2 * scale), rel=2e-5)
    hidden = vertical_absorption(Undeclared(peak_ne_m3=x0 * density(f), **layer), [f], top_km=300.0, params=tight, **ISO)
    assert hidden.total_db[0] == 0.0
    low = {"top_km": 120.0} | ISO
    dense = {"peak_ne_m3": 2 * density(f)} | layer
    turn = peak - scale * np.arccosh(np.sqrt(2))
    # a layer much thinner than the wavelength has no ray value, but it must be found
    assert vertical_absorption(Declared(**dense), [f], **low).reflection_km[0] == pytest.approx(turn, abs=1e-6)
    assert np.isnan(vertical_absorption(Undeclared(**dense), [f], **low).reflection_km[0])
