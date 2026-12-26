# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Doppler shift against the change of phase path of rays homed at other times, and against exact limits."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from skymamba.constants import RE_KM
from skymamba.contracts import MediumState, Mode, StructureState
from skymamba.errors import GridError, InputError, MissingInputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, PerturbedMedium
from skymamba.raytrace import magnetoionic
from skymamba.raytrace.doppler import doppler_shift_hz, phase_path_rate_km_s
from skymamba.raytrace.homing import follow, home
from skymamba.raytrace.ray3d import trace_one

C_KM_S = 299792.458
CHAPMAN = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50)


@dataclass(frozen=True)
class Rising:
    """A layer carried upwards at a constant speed: ne(h - v t)."""

    layer: object
    v_km_s: float = 0.03

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, np.asarray(alt_km) - self.v_km_s * time_s)
        return MediumState(m.ne_m3, m.grad_ne_m3_km, -self.v_km_s * m.grad_ne_m3_km[..., 2])


@dataclass(frozen=True)
class TravellingWave:
    """Density times 1 + A sin(kn north + ke east + kz up - w t): 250 km and 20 minutes, towards south-east, phase going down."""

    amplitude: float = 0.05
    period_s: float = 1200.0

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        lat, lon, alt = np.broadcast_arrays(np.radians(lat_deg), np.radians(lon_deg), np.asarray(alt_km, dtype=float))
        k = 2 * np.pi / 250.0
        ke, kn, kz, w = 0.6 * k, -0.8 * k, -2 * np.pi / 300.0, 2 * np.pi / self.period_s
        phase = RE_KM * (ke * lon + kn * lat) + kz * alt - w * time_s
        slope = self.amplitude * np.cos(phase)
        r, zero = RE_KM + alt, np.zeros(alt.shape)
        grad = np.stack([slope * ke * RE_KM / (r * np.cos(lat)), slope * kn * RE_KM / r, slope * kz], -1)
        return StructureState(1 + self.amplitude * np.sin(phase), grad, -w * slope, zero, np.zeros((*alt.shape, 3)), zero)


@pytest.mark.parametrize("layer", [CHAPMAN, ParabolicLayer(), EpsteinLayer(peak_ne_m3=1e12, peak_km=110, scale_km=0.3)])
@pytest.mark.parametrize("freq", [3e6, 8e6])
def test_vertical_echo_from_a_rising_layer_is_exact(layer, freq):
    """Straight up and back, a layer of any shape that rises at v adds 2 v of free space per second: a moving mirror."""
    medium = Rising(layer, v_km_s=0.03)
    ray = trace_one(medium, freq, 90.0, 0.0, tx_lat_deg=10, tx_lon_deg=20)
    assert ray.landed
    assert phase_path_rate_km_s(medium, ray) == pytest.approx(0.06, rel=1e-4)
    assert doppler_shift_hz(medium, ray) == pytest.approx(-2 * 0.03 / C_KM_S * freq, rel=1e-4)
    down = Rising(layer, v_km_s=-0.03)
    assert doppler_shift_hz(down, ray) == pytest.approx(2 * 0.03 / C_KM_S * freq, rel=1e-4)


def test_oblique_echo_from_a_thin_rising_layer_is_a_moving_mirror():
    """A thin layer reflects like a mirror at height h: P = 2 sqrt(R^2 + (R+h)^2 - 2 R (R+h) cos(D/2R)) at fixed distance D."""
    distance, height, v = 600.0, 110.0, 0.03
    medium = Rising(EpsteinLayer(peak_ne_m3=5e13, peak_km=height, scale_km=0.02), v)
    found = home(
        medium, 5e6, tx_lat_deg=0, tx_lon_deg=0, rx_lat_deg=0, rx_lon_deg=np.degrees(distance / RE_KM), max_elevation_deg=60
    )
    assert len(found) == 1
    apex, half = RE_KM + found[0].ray.alt_km.max(), distance / 2 / RE_KM
    leg = np.sqrt(RE_KM**2 + apex**2 - 2 * RE_KM * apex * np.cos(half))
    assert phase_path_rate_km_s(medium, found[0].ray) == pytest.approx(2 * v * (apex - RE_KM * np.cos(half)) / leg, rel=1e-3)


@pytest.mark.parametrize(
    ("medium", "freq"),
    [
        (Rising(CHAPMAN), 9e6),
        pytest.param(PerturbedMedium(CHAPMAN, [TravellingWave()]), 9e6, marks=pytest.mark.slow),
        (PerturbedMedium(CHAPMAN, [TravellingWave()]), 6e6),
    ],
)
def test_finite_difference_between_fixed_ends(medium, freq):
    ends = {"tx_lat_deg": 40.0, "tx_lon_deg": 5.0, "rx_lat_deg": 44.0, "rx_lon_deg": 12.0, "tol_km": 1e-5}
    followed = follow(medium, freq, [298.0, 300.0, 302.0], search_every=0, **ends)
    lasting = [f.rays for f in followed if f.ended_s is None]
    assert lasting
    for before, now, after in lasting:
        expected = (after.ray.phase_path_km[-1] - before.ray.phase_path_km[-1]) / 4.0
        assert phase_path_rate_km_s(medium, now.ray) == pytest.approx(expected, rel=0.01)
        assert doppler_shift_hz(medium, now.ray) == pytest.approx(-freq / C_KM_S * expected, rel=0.01)


def test_two_way_and_time():
    medium = PerturbedMedium(CHAPMAN, [TravellingWave()])
    ray = trace_one(medium, 9e6, 30.0, 45.0, tx_lat_deg=0, tx_lon_deg=0, time_s=100.0)
    one = doppler_shift_hz(medium, ray)
    assert doppler_shift_hz(medium, ray, two_way=True) == pytest.approx(2 * one)
    assert doppler_shift_hz(medium, ray, time_s=100.0) == one
    assert doppler_shift_hz(medium, ray, time_s=700.0) != pytest.approx(one, rel=0.01)
    with pytest.raises(MissingInputError):
        doppler_shift_hz(medium, replace(ray, meta={}))


def test_a_steady_ionosphere_gives_no_shift():
    ray = trace_one(CHAPMAN, 9e6, 30.0, 45.0, tx_lat_deg=0, tx_lon_deg=0)
    assert doppler_shift_hz(CHAPMAN, ray) == 0.0


def test_unknown_rate_is_an_error():
    class NoRate(ChapmanLayer):
        def state(self, *args):
            return replace(super().state(*args), dne_dt_m3_s=np.full(np.shape(args[0]), np.nan))

    ray = trace_one(NoRate(), 9e6, 30.0, 45.0, tx_lat_deg=0, tx_lon_deg=0)
    with pytest.raises(GridError):
        doppler_shift_hz(NoRate(), ray)


FIELD = (0.5e-5, 2e-5, -4e-5)
IN_FIELD = ChapmanLayer(peak_ne_m3=1e12, peak_km=300, scale_km=50, b_enu_t=FIELD)


@dataclass(frozen=True)
class RisingInField(Rising):
    """The field stays while the layer rises."""

    def state(self, *args, **kw):
        m = super().state(*args, **kw)
        return replace(m, b_t=np.broadcast_to(FIELD, (*m.ne_m3.shape, 3)).copy())


@pytest.mark.parametrize("mode", [Mode.O, Mode.X])
def test_vertical_echo_of_o_and_x_from_a_rising_layer(mode):
    """In a uniform field a layer that rises at v is a moving mirror for either wave: 2 v exactly."""
    medium = RisingInField(CHAPMAN, v_km_s=0.03)
    ray = magnetoionic.trace_one(medium, 5e6, 90.0, 0.0, mode=mode, tx_lat_deg=10, tx_lon_deg=20)
    assert phase_path_rate_km_s(medium, ray) == pytest.approx(0.06, rel=1e-4)


@pytest.mark.parametrize("mode", [Mode.O, Mode.X])
def test_o_and_x_between_fixed_ends(mode):
    """Against the change of the phase path of the ray to the same receiver 2 s before and after."""
    medium = PerturbedMedium(IN_FIELD, [TravellingWave()])
    ends = {"tx_lat_deg": 40.0, "tx_lon_deg": 5.0, "rx_lat_deg": 44.0, "rx_lon_deg": 12.0, "tol_km": 1e-5}
    fan = {"min_elevation_deg": 29.0, "max_elevation_deg": 34.0, "azimuth_half_width_deg": 4.0}
    (ray,) = follow(medium, 8e6, [298.0, 300.0, 302.0], mode=mode, search_every=0, **ends, **fan)
    assert ray.ended_s is None
    path = [h.ray.phase_path_km[-1] for h in ray.rays]
    assert phase_path_rate_km_s(medium, ray.rays[1].ray) == pytest.approx((path[2] - path[0]) / 4.0, rel=1e-3)


def test_o_and_x_need_the_field():
    ray = magnetoionic.trace_one(IN_FIELD, 9e6, 30.0, 45.0, mode=Mode.O, tx_lat_deg=0, tx_lon_deg=0)
    assert doppler_shift_hz(IN_FIELD, ray) == 0.0
    with pytest.raises(InputError, match="magnetic"):
        doppler_shift_hz(CHAPMAN, ray)
