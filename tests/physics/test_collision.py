# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Collision rates against numbers worked out by hand from the published forms (densities in cm^-3 there)."""

import numpy as np
import pytest

from skymamba.constants import EPS0_F_M, KB_J_K, ME_KG, QE_C
from skymamba.errors import InputError
from skymamba.parameters import Status, default_parameters
from skymamba.physics import collision as co


@pytest.mark.parametrize(
    ("species", "n_cm3", "te", "expected_hz"),
    [
        # Schunk and Nagy, Ionospheres, Table 4.6 forms, evaluated by hand
        ("N2", 1e10, 1000.0, 204.807),  # 0.233 * (1 - 0.121) * 1000
        ("O2", 1e10, 900.0, 113.568),  # 1.82 * (1 + 0.036 * 30) * 30
        ("O", 1e10, 400.0, 21.8584),  # 0.89 * (1 + 0.228) * 20
        ("He", 1e8, 1600.0, 1.84),  # 0.046 * 40
        ("H", 1e6, 900.0, 0.1185975),  # 0.0045 * (1 - 0.1215) * 30
    ],
)
def test_electron_neutral_by_hand(species, n_cm3, te, expected_hz):
    assert co.electron_neutral_species_hz(species, n_cm3 * 1e6, te) == pytest.approx(expected_hz, rel=1e-12)
    assert co.electron_neutral_hz(te, **{f"{species.lower()}_m3": n_cm3 * 1e6}) == pytest.approx(expected_hz, rel=1e-12)


def test_mixture_adds_and_broadcasts():
    got = co.electron_neutral_hz(np.array([900.0, 1600.0]), n2_m3=np.array([[1e16], [2e16]]), o_m3=1e15)
    by_hand = [[0.233 * 0.8911 * 900 + 0.089 * 1.513 * 30, 0.233 * 0.8064 * 1600 + 0.089 * 1.912 * 40]]
    by_hand += [[2 * 0.233 * 0.8911 * 900 + 0.089 * 1.513 * 30, 2 * 0.233 * 0.8064 * 1600 + 0.089 * 1.912 * 40]]
    assert np.allclose(got, by_hand, rtol=1e-12)


def test_electron_ion_by_hand():
    # 54.5 * 1e6 cm^-3 / 1000^1.5 = 54.5e6 / 31622.7766 = 1723.44 s^-1
    assert co.electron_ion_hz(1e12, 1000.0) == pytest.approx(1723.441, rel=1e-6)


def test_pressure_rate_by_hand():
    # Friedrich 2016, eq. 5.5: 6.41e5 m^2 s^-1 N^-1; 2.0 Pa is near 75 km
    assert co.mono_energetic_from_pressure_hz(2.0) == pytest.approx(1.282e6, rel=1e-12)


@pytest.mark.parametrize(("te", "k"), [(150.0, 7.10e5), (300.0, 6.47e5)])
def test_density_rate_against_the_handbook(te, k):
    """Friedrich 2016, p. 138, after the cross sections of Aggarwal and Setty 1980: K = nu_m/p at two temperatures, three digits."""
    n = 1e20
    assert co.mono_energetic_from_density_hz(n, te) / (n * KB_J_K * te) == pytest.approx(k, abs=0.005e5)


def test_density_rate_from_the_cross_section():
    """n v sigma with v = sqrt(2kT/m) and sigma = 6.713e-21 + 1.238e-21 T^0.5 m^2 (Friedrich 2016, eq. 2.9, fitted a second time there)."""
    n, te = 3e20, np.array([150.0, 200.0, 300.0, 600.0])
    by_hand = n * np.sqrt(2 * KB_J_K * te / ME_KG) * (6.713e-21 + 1.238e-21 * np.sqrt(te))
    assert np.allclose(co.mono_energetic_from_density_hz(n, te), by_hand, rtol=0.01)


def test_hot_electrons_collide_more_often():
    """The numbers of the docstring: 200 to 300 K in the same air."""
    cold, hot = co.mono_energetic_from_density_hz(1e20, [200.0, 300.0])
    assert hot / cold == pytest.approx(1.425, abs=0.005)
    for t, percent in ((190.0, 7), (220.0, 5)):
        ratio = co.mono_energetic_from_density_hz(1e20, t) / co.mono_energetic_from_pressure_hz(1e20 * KB_J_K * t)
        assert 100 * (ratio - 1) == pytest.approx(percent, abs=0.51)


def test_the_two_descriptions_of_the_d_region_agree():
    """Air at 200 K: 2/5 of the Schunk and Nagy rate is the mono-energetic one; two independent sources, so 10 % is expected."""
    p, t = 2.0, 200.0
    n = p / (KB_J_K * t)
    nu_en = co.electron_neutral_hz(t, n2_m3=0.78 * n, o2_m3=0.21 * n)
    assert co.mono_energetic_from_momentum_transfer_hz(nu_en) == pytest.approx(co.mono_energetic_from_pressure_hz(p), rel=0.1)
    assert co.mono_energetic_from_momentum_transfer_hz(5.0) == 2.0


def test_overrides_change_the_result():
    p = default_parameters().with_overrides(
        {"collision.nu_en_n2_a": 4.66e-17, "collision.nu_ei_a": 1.09e-4, "collision.nu_m_per_pa": 6.0e5}
    )
    assert co.electron_neutral_hz(500.0, n2_m3=1e16, params=p) == pytest.approx(2 * co.electron_neutral_hz(500.0, n2_m3=1e16))
    assert co.electron_ion_hz(1e11, 500.0, params=p) == pytest.approx(2 * co.electron_ion_hz(1e11, 500.0))
    assert co.mono_energetic_from_pressure_hz(1.0, params=p) == 6.0e5


def test_every_coefficient_in_the_file_is_used():
    """Changing any entry of the section changes some rate."""
    base = default_parameters()

    def rates(params):
        en = [co.electron_neutral_species_hz(s, 1e16, 700.0, params=params) for s in ("N2", "O2", "O", "He", "H")]
        mono = [
            co.mono_energetic_from_pressure_hz(1.0, params=params),
            co.mono_energetic_from_density_hz(1e20, 700.0, params=params),
        ]
        return [*en, co.electron_ion_hz(1e11, 700.0, params=params), *mono]

    keys = [p.key for p in base.params() if p.section == "collision"]
    assert len(keys) == 13
    for key in keys:
        assert rates(base.with_overrides({key: 1.5 * base.number(key)})) != rates(base)
        assert base.param(key).status is Status.SOURCED


@pytest.mark.parametrize(("n", "te", "ratio"), [(1e10, 3000.0, 0.891), (1e11, 300.0, 1.227), (1e12, 1000.0, 1.165)])
def test_electron_ion_against_spitzer(n, te, ratio):
    """4 sqrt(2 pi)/3 n e^4 L / ((4 pi eps0)^2 m^0.5 (kT)^1.5) with L = ln(12 pi n lD^3): the ratios quoted in the docstring."""
    kt, e4 = KB_J_K * te, (QE_C**2 / (4 * np.pi * EPS0_F_M)) ** 2
    rate = 4 * np.sqrt(2 * np.pi) / 3 * n * e4 / (np.sqrt(ME_KG) * kt**1.5)
    log = np.log(12 * np.pi * n * (EPS0_F_M * kt / (n * QE_C**2)) ** 1.5)
    assert co.electron_ion_hz(n, te) / rate == pytest.approx(15.0, abs=0.01)
    assert co.electron_ion_hz(n, te) / (rate * log) == pytest.approx(ratio, abs=1e-3)


def test_bad_input_and_validity():
    with pytest.raises(InputError, match="species"):
        co.electron_neutral_species_hz("Ar", 1e10, 500.0)
    with pytest.raises(InputError, match="te_k"):
        co.electron_neutral_hz(0.0, n2_m3=1e10)
    with pytest.raises(InputError, match="te_k"):
        co.electron_neutral_hz(-5.0)
    with pytest.raises(InputError, match="n2_m3"):
        co.electron_neutral_hz(300.0, n2_m3=-1.0)
    with pytest.raises(InputError, match="pressure_pa"):
        co.mono_energetic_from_pressure_hz(-1.0)
    with pytest.raises(InputError, match="n_m3"):
        co.mono_energetic_from_density_hz(-1.0, 200.0)
    with pytest.raises(InputError, match="te_k"):
        co.mono_energetic_from_density_hz(1e20, 0.0)
    # the N2 fit turns negative above 8264 K
    with pytest.raises(InputError, match="N2 fit"):
        co.electron_neutral_hz(9000.0, n2_m3=1e10)
    assert np.isnan(co.electron_neutral_hz(500.0, n2_m3=np.nan))
