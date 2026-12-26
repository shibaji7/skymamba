# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption per kilometre against the decay of a wave and the textbook weak-absorption formula."""

import numpy as np
import pytest

from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.physics import absorption_coefficient as ac
from skymamba.physics import appleton_hartree as ah


def test_decay_of_a_plane_wave():
    """20 log10 of the field of exp(-i k n z) over 1 km."""
    f, n = 5e6, np.array([0.9 - 2e-4j, 0.5 - 1e-3j, 1.0])
    k = 2 * np.pi * f / 299792.458
    expected = -20 * np.log10(abs(np.exp(-1j * k * n * 1.0)))
    assert np.allclose(ac.db_per_km(f, n), expected, atol=1e-13)


def test_hand_computed_value():
    # 8.685890 dB/Np * 2 pi 1e7 / 299792.458 km/s * 1e-4 = 0.182043 dB/km
    assert ac.db_per_km(1e7, 1 - 1e-4j) == pytest.approx(0.182043, rel=1e-5)


def test_non_deviative_by_hand():
    """The usual 4.6e-2 N nu/(omega^2 + nu^2) dB/km: e^2/(2 eps0 m c) = 5.31e-6 Np/m, times 8.686 dB/Np and 1000 m/km."""
    n, nu, f = 1e9, 1e6, 1e7
    w = 2 * np.pi * f
    assert ac.non_deviative_db_per_km(f, n, nu) == pytest.approx(4.6e-2 * n * nu / (w**2 + nu**2), rel=5e-3)


@pytest.mark.parametrize("mode", list(Mode))
def test_non_deviative_agrees_with_the_full_index_in_thin_plasma(mode):
    a = {"mode": mode, "b_t": 4.5e-5, "theta_deg": np.array([0.0, 20.0, 160.0, 180.0])}
    full = ac.db_per_km(2e7, ah.refractive_index(2e7, 1e8, nu_hz=1e6, **a))
    assert np.allclose(ac.non_deviative_db_per_km(2e7, 1e8, 1e6, **a), full, rtol=3e-3)


def test_non_deviative_misses_the_deviative_part():
    f, nu = 5e6, 1e3
    ne = 0.96 * f**2 / 80.6163  # n = 0.2
    full = ac.db_per_km(f, ah.refractive_index(f, ne, mode=Mode.ISOTROPIC, nu_hz=nu))
    assert full / ac.non_deviative_db_per_km(f, ne, nu) == pytest.approx(1 / 0.2, rel=1e-3)


def test_bad_input():
    with pytest.raises(InputError, match="freq_hz"):
        ac.db_per_km(0.0, 1.0)
    with pytest.raises(InputError, match="ne_m3"):
        ac.non_deviative_db_per_km(5e6, -1.0, 1.0)
