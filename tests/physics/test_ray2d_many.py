# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Many rays in one call: rays of their own places, several hops at once, an end on the ground, and thin layers that slope."""

import warnings

import numpy as np
import pytest

from skymamba.contracts import RayStatus, ThinLayer, thin_layers
from skymamba.errors import AccuracyWarning, InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SlopingLayer, SporadicELayer
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace.multihop import multihop, multihop_each
from skymamba.raytrace.ray2d import trace_each, trace_plane

TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -105.0}
F = ChapmanLayer(peak_ne_m3=8e11, peak_km=290.0, scale_km=45.0)
WAVE = TravellingWave(lat_deg=40.0, lon_deg=-105.0, amplitude=0.1, wavelength_km=300.0, period_s=1500.0, azimuth_deg=30.0)
TILTED = SporadicELayer(40.0, -105.0, foEs_hz=4e6, tilt_deg=0.3)
MEDIUM = PerturbedMedium(F, [WAVE, TILTED])


@pytest.fixture
def quiet():
    """The wave pushes rays out of the plane: that warning is no matter here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AccuracyWarning)
        yield


def same(a, b, *, atol=0.0):
    """Equal rays; numpy rounds the last digit by the place in an array, which grows to 1e-8 degrees and 1e-6 km along a ray."""
    assert a.status is b.status and a.alt_km.size == b.alt_km.size
    for name in ("lat_deg", "lon_deg", "alt_km", "group_path_km", "phase_path_km"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0, atol=atol)


@pytest.mark.usefixtures("quiet")
def test_each_ray_is_the_one_of_a_single_call():
    freq, el, az = [6e6, 9e6, 12e6], [20.0, 35.0, 8.0], [60.0, 200.0, -30.0]
    lat, lon = [40.0, 45.0, 38.0], [-105.0, -100.0, -110.0]
    together = trace_each(MEDIUM, freq, el, az, tx_lat_deg=lat, tx_lon_deg=lon)
    for i, ray in enumerate(together):
        options = {"tx_lat_deg": lat[i], "tx_lon_deg": lon[i]}
        alone = trace_plane(MEDIUM, freq[i], el[i], az[i], **options)[0]
        same(ray, alone, atol=1e-5)
        same(trace_each(MEDIUM, freq[i], el[i], az[i], **options)[0], alone)


@pytest.mark.usefixtures("quiet")
def test_hops_of_many_rays_are_those_of_one():
    freq, el, count = [6e6, 8e6, 30e6, 9e6], [20.0, 25.0, 60.0, 12.0], [3, 1, 2, 2]
    many = multihop_each(trace_each, MEDIUM, freq, el, 60.0, **TX, max_hops=count)
    assert [len(rays) for rays in many] == [3, 1, 1, 2]  # the third goes through
    for i, rays in enumerate(many):
        alone = multihop(trace_plane, MEDIUM, freq[i], el[i], 60.0, **TX, max_hops=count[i])
        assert len(alone) == len(rays)
        for a, b in zip(rays, alone, strict=True):
            same(a, b, atol=1e-5)
            assert a.meta["hop"] == b.meta["hop"]


@pytest.mark.usefixtures("quiet")
def test_rays_end_at_the_largest_distance():
    el = np.array([5.0, 15.0, 30.0, 45.0])
    free = trace_plane(MEDIUM, 8e6, el, 60.0, **TX)
    ended = trace_plane(MEDIUM, 8e6, el, 60.0, **TX, max_ground_km=1000.0)
    status = [r.status for r in ended]
    assert status[0] is RayStatus.MAX_LENGTH and RayStatus.GROUND in status
    for a, b in zip(free, ended, strict=True):
        if b.landed:
            same(a, b, atol=1e-5)
        else:
            assert b.group_path_km[-1] < a.group_path_km[-1]
    with pytest.raises(InputError, match="max_ground_km"):
        trace_plane(MEDIUM, 8e6, el, 60.0, **TX, max_ground_km=0.0)


def test_a_sloping_layer_knows_its_heights_over_every_place():
    layer = SporadicELayer(40.0, -105.0, foEs_hz=4e6, tilt_deg=0.8, tilt_azimuth_deg=70.0, billow_amplitude_km=1.0, rise_m_s=0.5)
    (thin,) = (t for t in thin_layers(PerturbedMedium(F, [layer])) if isinstance(t, SlopingLayer))
    rng = np.random.default_rng(3)
    lat, lon, t = 40.0 + rng.uniform(-6, 6, 400), -105.0 + rng.uniform(-6, 6, 400), 1200.0
    bottom, top, slope = thin.above(lat, lon, t)
    assert (top > bottom).all() and (bottom >= thin.bottom_km - 1e-9).all() and (top <= thin.top_km + 1e-9).all()
    assert (top - bottom).max() < 0.2 * (thin.top_km - thin.bottom_km)
    alt = np.linspace(20.0, 250.0, 4601)
    ne = layer.state(lat[:, None], lon[:, None], alt[None, :], t).added_ne_m3
    outside = (alt[None, :] < bottom[:, None]) | (alt[None, :] > top[:, None])
    assert ne[outside].max() < 0.011 * layer.added_peak_ne_m3 and ne.max() > 0.98 * layer.added_peak_ne_m3
    ahead = thin.above(lat + 1e-3, lon, t)[1]
    assert (np.abs(ahead - top) <= slope * np.radians(1e-3) * 6371.0 * 1.001 + 1e-9).all()


class _Everywhere:
    """The same medium, whose thin layer does not say where it is."""

    def __init__(self, medium):
        self.medium = medium

    def state(self, *args):
        return self.medium.state(*args)

    def thin_layers(self):
        return tuple(ThinLayer(t.bottom_km, t.top_km, t.scale_km) for t in thin_layers(self.medium))


@pytest.mark.usefixtures("quiet")
def test_short_steps_only_where_a_tilted_layer_is():
    el = np.array([12.0, 25.0, 40.0])
    medium = PerturbedMedium(F, [TILTED])
    near, everywhere = (trace_plane(m, 9e6, el, 60.0, **TX) for m in (medium, _Everywhere(medium)))
    for a, b in zip(near, everywhere, strict=True):
        assert a.status is b.status and a.alt_km.size < 0.6 * b.alt_km.size
        if a.landed:
            assert a.group_path_km[-1] == pytest.approx(b.group_path_km[-1], abs=1e-3)
            assert a.lat_deg[-1] == pytest.approx(b.lat_deg[-1], abs=1e-5)
