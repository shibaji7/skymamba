# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The maximum usable frequency belongs to a ray that arrives: something lands at the receiver just below it, and nothing just above."""

import numpy as np
import pytest

from skymamba.constants import RE_KM
from skymamba.contracts import StructureState
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.raytrace.ray2d import trace_plane
from skymamba.sounding import Limit, muf

from .cases import FAST

F_LAYER = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
PARAMS = FAST.with_overrides({"muf.scan_ratio": 1.15})
E_LAYER = ChapmanLayer(peak_ne_m3=2e11, peak_km=110.0, scale_km=8.0)
ZERO = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}


def along_equator(distance_km):
    return ZERO | {"rx_lat_deg": 0.0, "rx_lon_deg": float(np.degrees(distance_km / RE_KM))}


def landing_km(ray):
    return float(np.radians(ray.lon_deg[-1]) * RE_KM)


def both(e_layer=E_LAYER, f_layer=F_LAYER):
    """E and F layer together; densities add."""
    return PerturbedMedium(e_layer, [_Added(f_layer)])


class _Added:
    def __init__(self, layer):
        self.layer = layer

    def thin_layers(self):
        return self.layer.thin_layers()

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        nothing = np.zeros_like(m.ne_m3)
        return StructureState(
            factor=nothing + 1.0,
            grad_factor_km=np.zeros_like(m.grad_ne_m3_km),
            dfactor_dt_s=nothing,
            added_ne_m3=m.ne_m3,
            grad_added_m3_km=m.grad_ne_m3_km,
            dadded_dt_m3_s=nothing,
        )


def reaches(medium, freq_hz, distance_km, step_deg=0.04):
    """Whether two neighbours of a fine fan land on either side of the receiver, without a jump between them, or one lands there."""
    rays = trace_plane(medium, freq_hz, np.arange(1.0, 90.0, step_deg), 90.0, **ZERO, params=FAST)
    miss = np.array([landing_km(r) - distance_km if r.landed else np.nan for r in rays])
    top = np.array([r.meta["apex_km"] for r in rays])
    with np.errstate(invalid="ignore"):
        across = (miss[:-1] > 0) != (miss[1:] > 0)
        near = np.abs(np.diff(top)) < 15.0
        return bool((across & near & np.isfinite(miss[:-1] + miss[1:])).any())


@pytest.mark.slow
def test_muf_with_sporadic_e_belongs_to_a_ray_that_arrives():
    """Es of 8 MHz ends near 2100 km, and 44 MHz, where it stops reflecting, does not reach 3000 km."""
    medium = PerturbedMedium(F_LAYER, [SporadicELayer(lat_deg=0.0, lon_deg=13.0, foEs_hz=8e6)])
    found = muf(medium, **along_equator(3000.0), params=PARAMS)
    assert found.ray is not None
    assert landing_km(found.ray) == pytest.approx(3000.0, abs=0.0101)


@pytest.mark.parametrize(
    ("medium", "distance_km", "layer"), [(F_LAYER, 8000.0, None), (both(), 8000.0, "E"), (both(), 6000.0, "E")]
)
def test_muf_is_nan_beyond_one_hop(medium, distance_km, layer):
    found = muf(medium, **along_equator(distance_km), layer=layer, params=FAST)
    assert np.isnan(found.freq_hz) and found.ray is found.limit is None


def some_path(seed):
    """Random layers, with or without E and Es, and a distance from 200 to 6000 km."""
    g = np.random.default_rng(seed)
    f_layer = ChapmanLayer(peak_ne_m3=g.uniform(3e11, 2e12), peak_km=g.uniform(230, 380), scale_km=g.uniform(30, 60))
    e_layer = ChapmanLayer(peak_ne_m3=g.uniform(3e10, 2e11), peak_km=110.0, scale_km=8.0)
    medium = both(e_layer, f_layer) if g.random() < 0.6 else f_layer
    if g.random() < 0.5:
        es = SporadicELayer(lat_deg=0.0, lon_deg=0.0, foEs_hz=g.uniform(3e6, 9e6), thickness_km=g.uniform(0.5, 2.0))
        medium = PerturbedMedium(medium, [es])
    return medium, float(g.choice([g.uniform(200, 6000), g.uniform(1800, 3800)]))


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 4, 5, 9, 11, 14])  # all of 0 to 39 hold; 1, 4 and 5 found faults
def test_something_lands_just_below_the_muf_and_nothing_above(seed):
    medium, distance = some_path(seed)
    found = muf(medium, **along_equator(distance), params=PARAMS)
    if found.ray is None:
        above = np.arange(4e6, 60e6, 4e6)
    else:
        assert landing_km(found.ray) == pytest.approx(distance, abs=0.0101)
        assert found.ray.freq_hz == found.freq_hz
        if found.limit is not Limit.CUT:  # at a cut the ray is a high one next to penetration, which a plain fan does not see
            assert reaches(medium, found.freq_hz * (1 - 1e-3), distance, 0.005)
        above = found.freq_hz * np.array([1.0001, 1.003, 1.01, 1.03, 1.1, 1.3, 1.8])
    assert not [f for f in above if reaches(medium, f, distance)]
