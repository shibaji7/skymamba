# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Maps, highest affected frequency, spread, the formula of ITU-R P.533, and a daytime D region against it."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy import constants as c

from skymamba.absorption import ScaledMedium, absorption_map, absorption_spread, highest_affected_frequency, vertical_absorption
from skymamba.absorption.empirical import itu_p533_absorption_db
from skymamba.contracts import Mode, ThinLayer, thin_layers
from skymamba.errors import ConfigError, InputError, MissingInputError
from skymamba.ionosphere.analytic import LayeredMedium, ParabolicLayer, UniformMedium
from skymamba.parameters import load_parameters
from skymamba.physics.collision import electron_neutral_hz

from .absorption_cases import density

ISO = {"mode": Mode.ISOTROPIC}


class Tilted(UniformMedium):
    """Density that grows with latitude and longitude; nothing north of 40 degrees."""

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        k = 1 + np.broadcast_to(lat_deg, s.ne_m3.shape) / 10 + np.broadcast_to(lon_deg, s.ne_m3.shape) / 100 + time_s
        return replace(s, ne_m3=np.where(np.broadcast_to(lat_deg, s.ne_m3.shape) > 40, np.nan, k * s.ne_m3))


def test_map_equals_single_columns():
    m, f, lats, lons = Tilted(ne_m3=1e9, nu_hz=1e6), [5e6, 1e7], [0.0, 20.0, 50.0], [10.0, 30.0]
    a = absorption_map(m, f, lats, lons, top_km=90.0, time_s=2.0, two_way=True, **ISO)
    assert a.total_db.shape == (2, 3, 2)
    for i, lat in enumerate(lats[:2]):
        for j, lon in enumerate(lons):
            one = vertical_absorption(m, f, lat_deg=lat, lon_deg=lon, top_km=90.0, time_s=2.0, two_way=True, **ISO)
            assert np.allclose(a.total_db[:, i, j], one.total_db, rtol=1e-14)
    assert np.isnan(a.total_db[:, 2]).all() and np.isnan(a.reflection_km).all()


def test_map_larger_than_one_batch():
    a = absorption_map(ParabolicLayer(nu_hz=1e3), 5e6, np.linspace(-40, 40, 30), np.linspace(0, 90, 10), **ISO)
    assert a.total_db.shape == (1, 30, 10) and np.ptp(a.total_db) == 0 and a.reflection_km[0, 0, 0] > 200


def test_highest_affected_frequency_of_thin_plasma():
    """The loss is e^2/(2 eps0 m c) N nu/(omega^2 + nu^2) per metre, so the frequency for a given loss is known."""
    ne, nu, top, loss = 1e7, 5e6, 90.0, 0.07
    k = c.e**2 / (2 * c.epsilon_0 * c.m_e * c.c) * 8.685889638 * ne * nu * top * 1e3
    lats, lons = [0.0, 30.0], [0.0, 10.0, 20.0]
    factor = 1 + np.array(lats)[:, None] / 10 + np.array(lons) / 100
    expected = np.sqrt(k * factor / loss - nu**2) / (2 * np.pi)
    f = highest_affected_frequency(Tilted(ne_m3=ne, nu_hz=nu), lats, lons, top_km=top, loss_db=loss, **ISO)
    assert np.allclose(f, expected, rtol=1e-4)
    back = vertical_absorption(Tilted(ne_m3=ne, nu_hz=nu), f[1, 2], lat_deg=30.0, lon_deg=20.0, top_km=top, **ISO)
    assert back.total_db[0] == pytest.approx(loss, rel=3e-5)


def test_highest_affected_frequency_limits():
    how = {"top_km": 400.0, **ISO}
    assert np.isnan(highest_affected_frequency(UniformMedium(ne_m3=1.0, nu_hz=1e3), 0, 0, **how)[0, 0])
    assert np.isinf(highest_affected_frequency(UniformMedium(ne_m3=1e13, nu_hz=1e6), 0, 0, **how)[0, 0])
    assert np.isnan(highest_affected_frequency(Tilted(ne_m3=1e9, nu_hz=1e6), 50, 0, **how)[0, 0])
    # almost no collisions: only the reflected frequencies are lost
    f = highest_affected_frequency(ParabolicLayer(nu_hz=1.0, peak_ne_m3=density(9e6)), 0, 0, **how)
    assert f[0, 0] == pytest.approx(9e6, rel=2e-5)
    with pytest.raises(InputError, match="loss_db"):
        highest_affected_frequency(UniformMedium(nu_hz=1.0), 0, 0, loss_db=0.0, **how)
    with pytest.raises(InputError, match="lats"):
        highest_affected_frequency(UniformMedium(nu_hz=1.0), [np.nan], 0, **how)
    with pytest.raises(ConfigError, match="min_hz"):
        wrong = load_parameters(overrides={"highest_affected_frequency.min_hz": 1e9})
        highest_affected_frequency(UniformMedium(nu_hz=1.0), 0, 0, params=wrong, **how)


def slab_loss(medium, params):
    return vertical_absorption(medium, [1e7, 2e7], lat_deg=0, lon_deg=0, top_km=80.0, params=params, **ISO).total_db


def test_spread_of_a_thin_slab():
    """Few collisions and thin plasma: the loss is proportional to the density and to the collision frequency."""
    s = absorption_spread(slab_loss, UniformMedium(ne_m3=1e6, nu_hz=1e3), {"density": (0.8, 1.2), "collisions": (0.5, 2.0)})
    assert np.allclose(s.changed_db["density"] / s.base_db, [[0.8], [1.2]], rtol=1e-6)
    assert np.allclose(s.changed_db["collisions"] / s.base_db, [[0.5], [2.0]], rtol=1e-6)
    assert np.allclose(s.low_db / s.base_db, 0.5, rtol=1e-6) and np.allclose(s.high_db / s.base_db, 2.0, rtol=1e-6)
    assert np.allclose(s.combined_db / s.base_db, np.hypot(0.2, 1.0), rtol=1e-6)


def test_spread_from_a_collision_coefficient():
    def make(params):
        return UniformMedium(ne_m3=1e6, nu_hz=float(electron_neutral_hz(200.0, n2_m3=1e19, params=params)))

    s = absorption_spread(slab_loss, make, {"collision.nu_en_n2_a": (0.9, 1.1)})
    assert np.allclose(s.changed_db["collision.nu_en_n2_a"] / s.base_db, [[0.9], [1.1]], rtol=1e-3)
    with pytest.raises(InputError, match="give a function"):
        absorption_spread(slab_loss, make(None), {"collision.nu_en_n2_a": (0.9, 1.1)})


def test_bad_input_of_the_spread():
    m = UniformMedium(ne_m3=1e6, nu_hz=1e3)
    for bad in ({}, {"density": ()}):
        with pytest.raises(InputError, match="at least one"):
            absorption_spread(slab_loss, m, bad)
    with pytest.raises(ConfigError, match="no parameter"):
        absorption_spread(slab_loss, m, {"densty": (1.0,)})
    with pytest.raises(InputError, match="density_factor"):
        absorption_spread(slab_loss, m, {"density": (-1.0,)})
    with pytest.raises(MissingInputError, match="to scale"):
        ScaledMedium(UniformMedium(), collision_factor=2.0).state(0, 0, 100)
    assert ScaledMedium(UniformMedium(), 2.0).state(0, 0, 100).nu_hz is None


def test_itu_formula_by_hand():
    # 300 (1 + 0.0067 x 100) / (9 + 1)^2 = 5.01 dB; at 60 degrees incidence twice that
    how = {"at_noon": 300.0, "longitudinal_gyrofrequency_hz": 1e6, "chi_noon_deg": 30.0, "diurnal_exponent": 1.0, "r12": 100.0}
    assert itu_p533_absorption_db(9e6, chi_deg=30.0, **how) == pytest.approx(5.01)
    assert itu_p533_absorption_db(9e6, chi_deg=30.0, incidence_deg=60.0, **how) == pytest.approx(10.02)
    night = itu_p533_absorption_db(9e6, chi_deg=[102.0, 150.0], **how)
    assert np.allclose(night, 5.01 * 0.02 / np.cos(np.radians(0.881 * 30)))
    with pytest.raises(InputError, match="incidence_deg"):
        itu_p533_absorption_db(9e6, chi_deg=30.0, incidence_deg=90.0, **how)


@dataclass(frozen=True)
class SummerNoon(LayeredMedium):
    """D region of Thomson et al. (2017, JGR Space Physics): H' = 72.8 km, beta = 0.345 per km.

    Measured with VLF waves over the North Sea in July 2015, sun at 33 degrees from the zenith. The formula of the profile (Wait) is in the
    same paper. Above it a Chapman E layer with foE = 3.5 MHz at 108 km, scale 8 km, and nu_m = 6.41e5 p with p = 1 atm x exp(-h/6.9 km).
    These are typical values, chosen here.
    """

    def profile(self, alt_km):
        u = (alt_km - 108.0) / 8.0
        e_layer = density(3.5e6) * np.exp(0.5 * (1 - u - np.exp(-u)))
        wait = 1.43e13 * np.exp(-0.15 * 72.8 + 0.195 * (alt_km - 72.8))
        ne = np.where(alt_km < 90, wait, e_layer)  # they meet there: 7.4e9 and 6.7e9 m^-3
        return np.where(alt_km > 50, ne, 0.0), np.zeros(alt_km.shape)

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        return replace(s, nu_hz=2.5 * 6.41e5 * 101325 * np.exp(-np.broadcast_to(alt_km, s.ne_m3.shape) / 6.9))


def test_summer_noon_against_itu_p533():
    """An order of magnitude, not a truth. AT_noon = 310 read from Fig. 1 of P.533 at 52 N in July; R12 between 0 and 60.

    The formula gives 2.5 to 3.4 dB at 10 MHz, up and down.
    """
    m = SummerNoon(b_enu_t=(0.0, 1.8e-5, -4.4e-5))
    f = np.array([1e7, 2e7])
    a = vertical_absorption(m, f, lat_deg=52, lon_deg=0, mode=Mode.O, model="sen_wyller", top_km=130.0, two_way=True).total_db
    sun = {"chi_deg": 33.0, "chi_noon_deg": 33.0, "diurnal_exponent": 1.0}
    itu = itu_p533_absorption_db(f, at_noon=310.0, longitudinal_gyrofrequency_hz=1.23e6, r12=30.0, **sun)
    assert ((a / itu > 0.5) & (a / itu < 2.0)).all()


def test_scaled_medium_keeps_the_thin_layers():
    class Thin(UniformMedium):
        def thin_layers(self):
            return (ThinLayer(90.0, 100.0, 0.1),)

    assert thin_layers(ScaledMedium(Thin(), 2.0)) == (ThinLayer(90.0, 100.0, 0.1),)
    assert thin_layers(ScaledMedium(UniformMedium(), 2.0)) == ()


def test_highest_affected_frequency_needs_few_evaluations():
    points = [0]

    class Counted(Tilted):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            points[0] += np.size(alt_km)
            return super().state(lat_deg, lon_deg, alt_km, time_s)

    m = Counted(ne_m3=1e8, nu_hz=5e6)
    absorption_map(m, 1e7, 0, 0, top_km=90.0, **ISO)
    one = points[0]
    for model, evaluations in (("appleton_hartree", 7), ("sen_wyller", 11)):
        points[0] = 0
        f = highest_affected_frequency(m, 0, 0, top_km=90.0, model=model, **ISO)
        assert points[0] < evaluations * one
        back = vertical_absorption(m, f[0], lat_deg=0, lon_deg=0, top_km=90.0, model=model, **ISO)
        assert back.total_db[0] == pytest.approx(1.0, rel=3e-5)


def test_maps_refuse_bad_places_and_do_not_give_zero_for_plasma_on_the_ground():
    m = UniformMedium(ne_m3=1e13, nu_hz=1e3)
    for lat, lon in ((np.nan, 0.0), (0.0, np.nan), (-95.0, 0.0)):
        with pytest.raises(InputError, match="must be"):
            absorption_map(m, 5e6, lat, lon, top_km=50.0, **ISO)
        with pytest.raises(InputError, match="must be"):
            highest_affected_frequency(m, lat, lon, top_km=50.0, **ISO)
    assert np.isnan(absorption_map(m, 5e6, 0.0, 0.0, top_km=50.0, **ISO).total_db).all()
