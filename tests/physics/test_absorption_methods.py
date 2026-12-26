# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The four methods side by side, each against an index worked out from the dielectric tensor or by quadrature."""

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.absorption import METHODS, compare_methods
from skymamba.contracts import Mode
from skymamba.errors import InputError, MissingInputError
from skymamba.parameters import load_parameters

from .absorption_cases import C_KM_S, db_per_km, density, gyro_hz, index

ALT = np.array([70.0, 75.0, 80.0])
NE, TE, AIR, B = 1e9, 220.0, 5e20, 5e-5
GASES = {"n2_m3": np.full(3, 0.79 * AIR), "o2_m3": np.full(3, 0.21 * AIR)}
COLUMN = {"alt_km": ALT, "ne_m3": np.full(3, NE), "te_k": np.full(3, TE), "neutrals": GASES}
BY_HAND = {
    # s^-1: Schunk and Nagy, Table 4.6 forms, plus 5.45e-5 n Te^-1.5; and n k Te (2.637e6 Te^-0.5 + 4.945e5)
    "nu": 2.33e-17 * 0.79 * AIR * (1 - 1.21e-4 * TE) * TE
    + 1.82e-16 * 0.21 * AIR * (1 + 3.6e-2 * TE**0.5) * TE**0.5
    + 5.45e-5 * NE * TE**-1.5,
    "nu_m": AIR * 1.380649e-23 * TE * (2.637e6 / TE**0.5 + 4.945e5),
}


def between_levels(freqs, **how):
    """Loss and phase of the 10 km between the lowest and the highest level: the part under the lowest is taken off."""
    all_of_it, below = (compare_methods(freqs, top_km=top, **{**COLUMN, **how}) for top in (80.0, 70.0))
    return tuple(
        {n: a[n] - b[n] for n in METHODS} for a, b in ((x, y) for x, y in zip(_both(all_of_it), _both(below), strict=True))
    )


def _both(result):
    return result.absorption_db, result.excess_phase_rad


@pytest.mark.parametrize(("mode", "sign"), [(Mode.ISOTROPIC, 0), (Mode.O, 1), (Mode.X, -1)])
def test_each_method_in_a_uniform_column(mode, sign):
    f = 1e7
    loss, phase = between_levels([f], mode=mode, b_enu_t=(0.0, 0.0, B))
    name = {Mode.ISOTROPIC: "isotropic", Mode.O: "O", Mode.X: "X"}[mode]
    expected = {
        "ah_schunk_nagy": index(f, NE, BY_HAND["nu"], B, 0.0, name),
        "ah_5_2": index(f, NE, 2.5 * BY_HAND["nu_m"], B, 0.0, name),
        "ah_3_2": index(f, NE, 1.5 * BY_HAND["nu_m"], B, 0.0, name),
    }
    # Sen-Wyller along the field: the mean over a Maxwellian of 1/(q - i Z u), by quadrature
    q, z, norm = 1 + sign * gyro_hz(B) / f, BY_HAND["nu_m"] / (2 * np.pi * f), 8 / (3 * np.sqrt(np.pi))
    re, im = (
        quad(lambda v, k=k: norm * v**4 * np.exp(-(v**2)) * [q, z * v**2][k] / (q**2 + (z * v**2) ** 2), 0, 9)[0] for k in (0, 1)
    )
    expected["sen_wyller"] = np.conj(np.sqrt(np.conj(1 - NE / density(f) * (re + 1j * im))))
    assert tuple(loss) == METHODS
    for method, n in expected.items():
        assert loss[method][0] == pytest.approx(10 * db_per_km(f, n.imag), rel=2e-6)
        assert phase[method][0] == pytest.approx(10 * 2 * np.pi * f / C_KM_S * (n.real - 1), rel=2e-6)


@pytest.mark.parametrize(("factor", "limit", "closest"), [(1e-3, "ah_5_2", 1e-6), (1e3, "ah_3_2", 0.02), (1e4, "ah_3_2", 1e-3)])
def test_the_limits_of_sen_wyller(factor, limit, closest):
    """Few collisions: 5/2 nu_m. Many: 3/2 nu_m. The distance from the limit is that of the mean over a Maxwellian, by quadrature."""
    f, share = 5e6, {"ah_5_2": 2.5, "ah_3_2": 1.5}[limit]
    column = {**COLUMN, "neutrals": {n: factor * v for n, v in GASES.items()}}
    loss = compare_methods([f], mode=Mode.ISOTROPIC, **column).absorption_db
    z, norm = factor * BY_HAND["nu_m"] / (2 * np.pi * f), 8 / (3 * np.sqrt(np.pi))
    # v = w / sqrt(z) keeps the narrow part near zero in view
    mean = quad(lambda w: norm * w**6 / z**2.5 * np.exp(-(w**2) / z) / (1 + w**4), 0, 9 * np.sqrt(z), limit=1000)[0]
    expected = mean / (share * z / (1 + (share * z) ** 2))
    assert loss["sen_wyller"][0] / loss[limit][0] == pytest.approx(expected, rel=2e-5)
    assert abs(expected - 1) < closest


def test_shape_two_way_and_reflection():
    f = [1e7, 3e7]
    one, two = (compare_methods(f, mode=Mode.ISOTROPIC, two_way=k, **COLUMN) for k in (False, True))
    for a, b in zip(_both(one), _both(two), strict=True):
        assert all(np.allclose(b[n], 2 * a[n], rtol=1e-14) and a[n].shape == (2,) for n in METHODS)
    assert one.meta["top_km"] == 80.0 and two.two_way
    dense = {**COLUMN, "ne_m3": np.array([1e9, 1e10, 1e12])}
    turned = compare_methods([3e6], mode=Mode.ISOTROPIC, **dense)
    assert all(np.isnan(turned.excess_phase_rad[n][0]) and turned.absorption_db[n][0] > 0 for n in METHODS)


def test_wrong_input_and_parameters():
    with pytest.raises(MissingInputError, match="o2_m3"):
        compare_methods([1e7], mode=Mode.O, **{**COLUMN, "neutrals": {"n2_m3": GASES["n2_m3"]}})
    with pytest.raises(MissingInputError, match="magnetic field"):
        compare_methods([1e7], mode=Mode.O, **COLUMN)
    with pytest.raises(InputError, match="te_k"):
        compare_methods([1e7], mode=Mode.ISOTROPIC, **{**COLUMN, "te_k": np.zeros(3)})
    more = load_parameters(overrides={"collision.nu_m_warm_a": 5.274e6})
    a, b = (compare_methods([3e7], mode=Mode.ISOTROPIC, params=p, **COLUMN).absorption_db for p in (None, more))
    assert b["sen_wyller"][0] > a["sen_wyller"][0] and b["ah_schunk_nagy"][0] == a["ah_schunk_nagy"][0]
