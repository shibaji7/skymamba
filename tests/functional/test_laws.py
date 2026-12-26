# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Laws that hold for whole calculations, whatever the numbers in them: conservation, the way back, Fermat's principle, Faraday rotation."""

import datetime as dt
from functools import partial

import numpy as np
import pytest
from scipy import constants as si

from skymamba.constants import C_KM_S, RE_KM
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.medium import GridMedium, ProfileMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace import magnetoionic, ray3d
from skymamba.raytrace.doppler import phase_path_rate_km_s
from skymamba.raytrace.homing import follow, home
from skymamba.raytrace.multihop import multihop

AT = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
LINK = AT | {"rx_lat_deg": 45.0, "rx_lon_deg": -72.0}
WAVE = TravellingWave(
    amplitude=0.1, wavelength_km=300.0, period_s=1800.0, lat_deg=42.5, lon_deg=-76.0, azimuth_deg=135.0, tilt_deg=30.0
)
ALT = np.arange(80.0, 501.0, 2.0)
NE = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0).state(0.0, 0.0, ALT).ne_m3
TRACERS = {
    Mode.ISOTROPIC: ray3d.trace_one,
    Mode.O: partial(magnetoionic.trace_one, mode=Mode.O),
    Mode.X: partial(magnetoionic.trace_one, mode=Mode.X),
}
SLOW_WAVES = [Mode.ISOTROPIC, *(pytest.param(m, marks=pytest.mark.slow) for m in (Mode.O, Mode.X))]


def textbook_index(ray, medium):
    """Refractive index at the points of a ray: 1 - X, or the Appleton-Hartree equation as it is printed (the upper sign is O)."""
    m = medium.state(ray.lat_deg, ray.lon_deg, ray.alt_km)
    x = m.ne_m3 * si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e * ray.freq_hz**2)
    if ray.mode is Mode.ISOTROPIC:
        return np.sqrt(1 - x)
    y = m.b_t * si.e / (2 * np.pi * si.m_e * ray.freq_hz)
    along2 = np.einsum("ij,ij->i", y, ray.direction) ** 2
    t = (np.einsum("ij,ij->i", y, y) - along2) / (2 * (1 - x))
    return np.sqrt(1 - x / (1 - t + (1 if ray.mode is Mode.O else -1) * np.sqrt(t**2 + along2)))


@pytest.mark.parametrize("mode", list(Mode))
def test_the_turn_about_the_axis_is_kept_over_three_hops(mode):
    """Density and field do not depend on longitude, so ``r cos(latitude) n t_east`` is constant (Noether; on a sphere, Bouguer).

    The density falls to a half towards the north, so nothing else is constant: the azimuth changes from hop to hop. The ground keeps the
    invariant as well, since it reflects in the horizontal plane.
    """
    lat, lon = np.arange(-20.0, 71.0, 5.0), np.arange(-180.0, 181.0, 30.0)
    ne = (0.75 - 0.25 * np.tanh((lat - 35.0) / 12.0))[:, None, None] * NE
    medium = GridMedium(lat, lon, ALT, np.broadcast_to(ne, (lat.size, lon.size, ALT.size)), b_enu_t=(0.0, 2e-5, -4e-5))
    for elevation, azimuth in ((20.0, 60.0), (35.0, 300.0)):
        hops = multihop(TRACERS[mode], medium, 8e6, elevation, azimuth, max_hops=3, **AT)
        assert [hop.landed for hop in hops] == [True] * 3
        assert abs(hops[-1].meta["azimuth_deg"] - azimuth) > 5.0
        kept = np.concatenate(
            [(RE_KM + h.alt_km) * np.cos(np.radians(h.lat_deg)) * textbook_index(h, medium) * h.direction[:, 0] for h in hops]
        )
        assert np.abs(kept / kept[0] - 1.0).max() < 1e-7


@pytest.mark.parametrize("mode", SLOW_WAVES)
def test_a_link_is_the_same_in_both_directions(mode):
    """Search the rays from A to B and from B to A, through a wave and in a dipole field: the same rays, each in the other direction."""
    medium = PerturbedMedium(ProfileMedium(ALT, NE, b_enu_t=DipoleField(dt.datetime(2024, 6, 1))), [WAVE])
    turned = {"tx_lat_deg": 45.0, "tx_lon_deg": -72.0, "rx_lat_deg": 40.0, "rx_lon_deg": -80.0}
    fan = {"min_elevation_deg": 20.0, "max_elevation_deg": 60.0, "tol_km": 1e-4}
    there, back = (home(medium, 10e6, mode=mode, **places, **fan) for places in (LINK, turned))
    assert len(there) == len(back) > 0
    for a, b in zip(there, back, strict=True):
        assert abs(a.azimuth_deg - 50.0) < 10.0
        # the phase path changes by at most the distance between the landing point and the receiver
        assert abs(a.ray.phase_path_km[-1] - b.ray.phase_path_km[-1]) < a.miss_km + b.miss_km + 1e-5
        assert a.ray.group_path_km[-1] == pytest.approx(b.ray.group_path_km[-1], abs=1e-3)
        np.testing.assert_allclose(a.ray.direction[-1], -b.ray.direction[0], atol=1e-6)


@pytest.mark.parametrize("mode", SLOW_WAVES)
def test_the_doppler_shift_adds_up_to_the_phase_path(mode):
    """A wave goes by once. The shift, from one ray at a time, integrates to the phase paths of the rays, and to nothing over the period.

    The rate is periodic, so its integral is taken from its Fourier series, which is exact but for harmonics above the eighth.
    """
    medium, n, period = PerturbedMedium(ChapmanLayer(b_enu_t=(5e-6, 2e-5, -4e-5)), [WAVE]), 16, 1800.0
    times, fan = np.arange(n + 1) * period / n, {"min_elevation_deg": 20.0, "max_elevation_deg": 36.0, "tol_km": 1e-5}
    (link,) = follow(medium, 10e6, times, search_every=0, mode=mode, **LINK, **fan)
    assert link.ended_s is None
    rate = np.array([phase_path_rate_km_s(medium, r.ray) for r in link.rays])
    phase_path = np.array([r.ray.phase_path_km[-1] for r in link.rays])
    assert np.ptp(phase_path) > 1.0
    assert phase_path[-1] == pytest.approx(phase_path[0], abs=1e-4)
    assert abs(rate[:-1].mean()) < 1e-6 * np.abs(rate).max()
    c, k = np.fft.rfft(rate[:-1]), 2 * np.pi * np.arange(n // 2 + 1) / period
    integral = np.fft.irfft(np.concatenate([[0.0], c[1:] / (1j * k[1:])]), n)
    np.testing.assert_allclose(integral, phase_path[:-1] - phase_path[:-1].mean(), atol=1e-3)


def test_o_and_x_together_are_faraday_rotation():
    """Far above the critical frequency a linear wave turns by ``e^3/(8 pi^2 eps0 m^2 c f^2)`` times the integral of ``N B`` along the ray.

    That is half of the phase between O and X. The formula leaves out terms of the order of X, so the difference must fall as 1/f^2.
    """
    medium = ProfileMedium(ALT, NE, b_enu_t=DipoleField(dt.datetime(2024, 6, 1)))
    h = np.linspace(70.0, 490.0, 20001)
    m = medium.state(40.0, -80.0, h)
    content = np.trapezoid(m.ne_m3 * np.abs(m.b_t[:, 2]), 1e3 * h)
    miss = []
    for freq_hz in (100e6, 200e6, 400e6):
        o, x = (TRACERS[mode](medium, freq_hz, 90.0, 0.0, stop_alt_km=490.0, **AT) for mode in (Mode.O, Mode.X))
        rotation = np.pi * freq_hz / C_KM_S * (o.phase_path_km[-1] - x.phase_path_km[-1])
        formula = si.e**3 / (8 * np.pi**2 * si.epsilon_0 * si.m_e**2 * si.c * freq_hz**2) * content
        largest_x = 1e12 * si.e**2 / (4 * np.pi**2 * si.epsilon_0 * si.m_e * freq_hz**2)
        miss.append(rotation / formula - 1)
        assert 0 < miss[-1] < largest_x
    np.testing.assert_allclose(np.divide(miss[:-1], miss[1:]), 4.0, rtol=0.02)
