# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Which collision frequency goes where: Appleton-Hartree against Sen-Wyller, and the share of the neutrals."""

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.absorption import vertical_absorption
from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, UniformMedium
from skymamba.parameters import load_parameters

from .absorption_cases import db_per_km, density, gyro_hz

SITE = {"lat_deg": 0.0, "lon_deg": 0.0}
B20 = (0.0, 5e-5 * np.sin(np.radians(20.0)), 5e-5 * np.cos(np.radians(20.0)))


def slab(f, nu, b=B20, ne=1e8, **how):
    return vertical_absorption(UniformMedium(ne_m3=ne, nu_hz=nu, b_enu_t=b), f, top_km=10.0, **SITE, **how).total_db


@pytest.mark.parametrize(("mode", "sign"), [(Mode.ISOTROPIC, 0), (Mode.O, 1), (Mode.X, -1)])
@pytest.mark.parametrize("nu_m", [1e5, 3.3e6, 2e7])
def test_sen_wyller_slab_against_the_mean_over_energies(mode, sign, nu_m):
    """Along the field n^2 = 1 - X <1/(1 +- Y - i Z u)>, the mean over a Maxwellian by quadrature. The medium holds 5/2 nu_m."""
    f, ne = 5e6, 3e10
    q, z = 1 + sign * gyro_hz(5e-5) / f, nu_m / (2 * np.pi * f)
    norm = 4 / (3 * np.sqrt(np.pi))
    # u = v^2 removes the root at zero
    re, im = (
        quad(lambda v, k=k: norm * 2 * v**4 * np.exp(-(v**2)) * [q, z * v**2][k] / (q**2 + (z * v**2) ** 2), 0, 9)[0]
        for k in (0, 1)
    )
    n = np.sqrt(1 - ne / density(f) * (re + 1j * im))
    out = slab([f], 2.5 * nu_m, b=(0.0, 0.0, 5e-5), ne=ne, mode=mode, model="sen_wyller")
    assert out[0] == pytest.approx(10 * db_per_km(f, n.imag), rel=1e-8)


def test_the_models_agree_where_collisions_are_few():
    """Appleton-Hartree with nu = 5/2 nu_m, the nu of the medium."""
    for mode in Mode:
        ah, sw = (slab([5e6, 1e7], 2.5e3, mode=mode, model=m) for m in ("appleton_hartree", "sen_wyller"))
        assert np.allclose(sw, ah, rtol=1e-6)


@pytest.mark.parametrize(
    ("nu_m", "f", "o_percent", "x_percent", "digit"),
    [
        (3.3e6, 3e6, 10, 20, 0.5),
        (3.3e6, 5e6, 5, 12, 0.5),
        (3.3e6, 1e7, 1.9, 3.1, 0.05),
        (6.7e5, 3e6, 0.6, 3.6, 0.05),
        (6.7e5, 5e6, 0.3, 0.8, 0.05),
    ],
)
def test_excess_of_appleton_hartree_in_the_d_region(nu_m, f, o_percent, x_percent, digit):
    """The table of `skymamba.physics.collision`: 70 and 80 km, thin plasma, 5e-5 T at 20 degrees."""
    for mode, percent in ((Mode.O, o_percent), (Mode.X, x_percent)):
        ah, sw = (slab([f], 2.5 * nu_m, mode=mode, model=m)[0] for m in ("appleton_hartree", "sen_wyller"))
        assert 100 * (ah / sw - 1) == pytest.approx(percent, abs=digit * 1.001)


def test_share_of_the_neutrals():
    f, nu = [4e6], 8e6
    how = {"mode": Mode.X, "model": "sen_wyller"}
    assert slab(f, nu, neutral_share=1.0, **how) == slab(f, nu, **how)
    assert slab(f, nu, neutral_share=0.0, **how) == pytest.approx(slab(f, nu, mode=Mode.X), rel=1e-14)
    low, middle, high = (slab(f, nu, neutral_share=s, **how)[0] for s in (1.0, 0.5, 0.0))
    assert low < middle < high
    by_height = slab(f, nu, neutral_share=lambda lat, lon, alt: np.where(alt < 5.0, 1.0, 0.0), **how)[0]
    assert by_height == pytest.approx(0.5 * (low + high), rel=1e-6)
    default = load_parameters(overrides={"absorption.neutral_share": 0.5})
    assert slab(f, nu, params=default, **how)[0] == middle


@pytest.mark.parametrize("mode", [Mode.O, Mode.X])
def test_share_has_no_effect_where_ions_matter(mode):
    """The reason why the default, all neutral, is safe: reflection in the F region at 3 MHz with nu = 1e4 s^-1."""
    m = ChapmanLayer(nu_hz=1e4, b_enu_t=(0.0, 2e-5, -4.5e-5), peak_ne_m3=density(8e6))
    a, b = (vertical_absorption(m, [3e6], mode=mode, model="sen_wyller", neutral_share=s, **SITE).total_db[0] for s in (0.0, 1.0))
    assert a == pytest.approx(b, rel=1.3e-5)


def test_wrong_use_is_refused():
    with pytest.raises(InputError, match="no effect"):
        slab([5e6], 1e6, mode=Mode.O, neutral_share=0.5)
    for bad in (1.5, -0.1, np.nan, lambda lat, lon, alt: alt):
        with pytest.raises(InputError, match="between 0 and 1"):
            slab([5e6], 1e6, mode=Mode.O, model="sen_wyller", neutral_share=bad)
