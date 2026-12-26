# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""O and X waves at the ground, against the plasma tensor, Fresnel's equations, conservation of power and reciprocity."""

import itertools
from functools import partial

import numpy as np
import pytest
from scipy import constants as si

from skymamba.contracts import Mode
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.parameters import default_parameters
from skymamba.physics.ground import KINDS, Ground, fresnel, reflected_share, wave_field
from skymamba.raytrace import ray3d
from skymamba.raytrace.magnetoionic import trace
from skymamba.raytrace.multihop import ground_loss_db, multihop

UP = np.array([0.0, 0.0, 1.0])
WAVES = (Mode.O, Mode.X)
MIRROR = Ground(1.0, 1e12)
DIP_65 = 5e-5 * np.array([0.0, np.cos(np.radians(65.0)), -np.sin(np.radians(65.0))])
AT = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}


def way(elevation_deg, azimuth_deg):
    """Unit vector (east, north, up)."""
    e, a = np.radians([elevation_deg, azimuth_deg])
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def tensor_waves(freq_hz, k, b_t):
    """Both waves from the equation of motion of an electron, ``i w m v = -e (E + v x B)``: thin plasma keeps what it does not turn."""
    turn = np.array([[0, -b_t[2], b_t[1]], [b_t[2], 0, -b_t[0]], [-b_t[1], b_t[0], 0]])  # turn @ v is B x v
    current = np.linalg.inv(2j * np.pi * freq_hz * si.m_e * np.eye(3) - si.e * turn) * si.e**2  # J = -e v for the field E
    across = np.linalg.svd(k[None])[2][1:]
    values, vectors = np.linalg.eig(across @ current @ across.T)
    # the X wave is moved more by the plasma
    x, o = np.argsort(-np.abs(values))
    return {Mode.O: vectors[:, o] @ across, Mode.X: vectors[:, x] @ across}


def share(freq_hz, k, ground, arrives, leaves, b_t=DIP_65, b_up_t=None):
    b_up_t = b_t if b_up_t is None else b_up_t
    return reflected_share(freq_hz, k, UP, ground, b_down_t=b_t, b_up_t=b_up_t, arrives=arrives, leaves=leaves)


def test_the_waves_are_those_of_the_equation_of_motion():
    rng = np.random.default_rng(1)
    for _ in range(100):
        k, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        freq, b_t = rng.uniform(2e6, 3e7), b * rng.uniform(2e-5, 6e-5)
        for mode, expected in tensor_waves(freq, k, b_t).items():
            mine = wave_field(freq, k, b_t, mode)
            assert abs(np.vdot(mine, expected)) == pytest.approx(1.0, abs=1e-10)
            assert abs(mine @ k) < 1e-12


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_waves_along_and_across_the_field(sign):
    along = {m: wave_field(1e7, UP, sign * 5e-5 * UP, m) for m in WAVES}
    for field in along.values():  # circles
        assert abs(field[0]) == pytest.approx(abs(field[1]), rel=1e-12)
    assert abs(np.vdot(along[Mode.O], along[Mode.X])) < 1e-12
    level = wave_field(1e7, way(0.0, 90.0), sign * np.array([0.0, 5e-5, 0.0]), Mode.O)
    np.testing.assert_allclose(np.abs(level), [0, 1, 0], atol=1e-12)


def test_fresnel_at_known_angles():
    glass = Ground(4.0, 0.0)
    across, within = fresnel(1e7, 90.0, glass)
    assert across == pytest.approx(-1 / 3)
    assert within == pytest.approx(1 / 3)
    brewster = np.degrees(np.arctan(1 / np.sqrt(4.0)))  # above the horizon
    assert abs(fresnel(1e7, brewster, glass)[1]) < 1e-12
    np.testing.assert_allclose(fresnel(1e7, [1.0, 40.0], MIRROR), [[-1, -1], [1, 1]], atol=1e-4)


def test_the_two_waves_that_leave_have_the_power_that_is_reflected():
    rng = np.random.default_rng(2)
    for _ in range(60):
        k = way(-rng.uniform(1, 90), rng.uniform(0, 360))
        freq, ground, wave = rng.uniform(2e6, 3e7), Ground.of(str(rng.choice(KINDS))), WAVES[rng.integers(2)]
        level = np.cross(k, UP) / np.linalg.norm(np.cross(k, UP))
        field = tensor_waves(freq, k, DIP_65)[wave]
        across, within = fresnel(freq, np.degrees(np.arcsin(-k[2])), ground)
        power = abs(across * (field @ level)) ** 2 + abs(within * (field @ np.cross(level, k))) ** 2
        assert sum(share(freq, k, ground, wave, m) for m in WAVES) == pytest.approx(power, rel=1e-9)


def test_steep_waves_stay_and_low_waves_along_the_meridian_change():
    for wave, other in (WAVES, WAVES[::-1]):
        assert share(1e7, -UP, MIRROR, wave, wave) == pytest.approx(1.0, abs=1e-4)
        for azimuth in (0.0, 180.0):
            assert share(1.5e7, way(-5.0, azimuth), MIRROR, wave, other) > 0.98
    # half way: the reflected wave goes exactly across the field, so its two waves are lines and share a circle
    assert share(3e7, way(-25.0, 180.0), MIRROR, Mode.O, Mode.X, b_t=5e-5 * way(65.0, 180.0)) == pytest.approx(0.5, abs=0.05)


def test_the_way_back_in_the_opposite_field_has_the_same_share():
    """Reciprocity. In the same field it does not hold over a ground with losses."""
    rng = np.random.default_rng(3)
    apart = 0.0
    for _ in range(40):
        k = way(-rng.uniform(2, 88), rng.uniform(0, 360))
        back = -(k - 2 * k[2] * UP)
        near, far = DIP_65, 4.5e-5 * way(-50.0, 10.0)
        for a, b in itertools.product(WAVES, WAVES):
            there = share(9e6, k, Ground.of("wet"), a, b, near, far)
            assert share(9e6, back, Ground.of("wet"), b, a, -far, -near) == pytest.approx(there, rel=1e-9)
            apart = max(apart, abs(share(9e6, back, Ground.of("wet"), b, a, far, near) - there))
    assert apart > 0.05


def test_loss_between_hops_across_the_field_is_that_of_fresnel():
    """On the magnetic equator to the east the O wave has a level electric field and the X wave a level magnetic field: nothing mixes."""
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(0.0, 4e-5, 0.0))
    ground = Ground.of("medium_dry")
    for waves in itertools.product(WAVES, repeat=2):
        hops = multihop(
            [partial(trace, mode=w) for w in waves], medium, 1e7, 25.0, 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0, max_hops=2
        )
        assert [h.mode for h in hops] == list(waves)
        loss = ground_loss_db(medium, hops, ground)
        if waves[0] is waves[1]:
            coefficient = fresnel(1e7, 25.0, ground)[WAVES.index(waves[0])]
            assert loss == pytest.approx(-20 * np.log10(abs(coefficient)), abs=1e-5)
        else:
            assert loss > 100.0


def test_loss_of_three_hops_is_the_sum_and_of_one_is_none():
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(1e-5, 2e-5, -4e-5))
    hops = multihop(partial(trace, mode=Mode.O), medium, 1e7, 30.0, 40.0, max_hops=3, **AT)
    first, second = (ground_loss_db(medium, hops[i : i + 2], "sea") for i in (0, 1))
    assert ground_loss_db(medium, hops, "sea") == pytest.approx(first + second, rel=1e-12)
    assert ground_loss_db(medium, hops[:1], "sea") == 0.0


def test_a_layer_below_the_limiting_height_and_a_field_known_only_above():
    """The highest point counts if a ray stays below; the lowest one with a field if the medium begins higher up."""
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(1e-5, 2e-5, -4e-5))

    class FieldAbove:
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            m = medium.state(lat_deg, lon_deg, alt_km, time_s)
            m.b_t[np.asarray(alt_km) < 150.0] = np.nan
            return m

    hops = multihop(partial(trace, mode=Mode.X), medium, 1e7, 30.0, 40.0, max_hops=2, **AT)
    usual = ground_loss_db(medium, hops, "wet")
    assert ground_loss_db(FieldAbove(), hops, "wet") == pytest.approx(usual, abs=0.1)
    above_all = default_parameters().with_overrides({"ground.limiting_height_km": 900.0})
    assert ground_loss_db(medium, hops, "wet", params=above_all) == pytest.approx(usual, abs=0.5)


def test_refusals():
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(1e-5, 2e-5, -4e-5))
    hops = multihop(partial(trace, mode=Mode.O), medium, 1e7, 30.0, 40.0, max_hops=2, **AT)
    with pytest.raises(InputError, match="ground must be"):
        Ground.of("mud")
    for bad in ((0.5, 1.0), (3.0, -1.0), (np.nan, 1.0)):
        with pytest.raises(InputError, match="a ground needs"):
            Ground(*bad)
    with pytest.raises(InputError, match="does not come down"):
        share(1e7, UP, MIRROR, Mode.O, Mode.O)
    with pytest.raises(InputError, match="not zero"):
        wave_field(1e7, UP, [0.0, 0.0, 0.0], Mode.O)
    with pytest.raises(InputError, match="gives none"):
        ground_loss_db(ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0), hops, "sea")
    with pytest.raises(InputError, match="of the O and X waves"):
        ground_loss_db(medium, multihop(ray3d.trace, medium, 1e7, 30.0, 40.0, max_hops=2, **AT), "sea")
    with pytest.raises(InputError, match="as many tracers"):
        multihop([partial(trace, mode=Mode.O)], medium, 1e7, 30.0, 40.0, max_hops=2, **AT)
