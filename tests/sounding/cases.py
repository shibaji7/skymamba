# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Media and places shared by the tests of skymamba.sounding."""

from dataclasses import dataclass

import numpy as np

from skymamba.contracts import MediumState, ThinLayer
from skymamba.ionosphere.analytic import ChapmanLayer, LayeredMedium, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.parameters import default_parameters
from skymamba.tools import geo
from skymamba.units import plasma_frequency_hz

from .quasi_parabolic import RE_KM

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}
TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
SECH2_FWHM = 2 * np.arccosh(np.sqrt(2.0))
# The error control of the tracer does the work: landing points stay within 1e-6 km, in a third of the time. Safe for these media only,
# because they declare every layer.
FAST = default_parameters().with_overrides({"ray2d.max_step_km": 100.0, "ray2d.max_height_step_km": 20.0, "muf.scan_ratio": 1.4})


@dataclass(frozen=True)
class QuasiParabolic(LayeredMedium):
    """The layer of `quasi_parabolic`."""

    peak_ne_m3: float = 1e12
    peak_km: float = 300.0
    half_km: float = 100.0

    @property
    def shape(self):
        return float(plasma_frequency_hz(self.peak_ne_m3)), self.peak_km, self.half_km

    def thin_layers(self):
        return (ThinLayer(self.peak_km - self.half_km, self.peak_km + self.half_km, self.half_km),)

    def profile(self, alt_km):
        rm, rb, r = RE_KM + self.peak_km, RE_KM + self.peak_km - self.half_km, RE_KM + alt_km
        u = (r - rm) / self.half_km * rb / r
        inside = (r > rb) & (u < 1)
        slope = -2 * self.peak_ne_m3 * u * rb * rm / (self.half_km * r * r)
        return np.where(inside, self.peak_ne_m3 * (1 - u * u), 0.0), np.where(inside, slope, 0.0)


@dataclass(frozen=True)
class NorthwardGradient:
    """A layer whose density grows towards north as ``exp(part_per_deg (lat - 40))``; along a meridian all is in one plane."""

    layer: LayeredMedium
    part_per_deg: float

    def thin_layers(self):
        return self.layer.thin_layers()

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        m = self.layer.state(lat_deg, lon_deg, alt_km, time_s)
        lat, alt = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), np.asarray(alt_km, dtype=float))
        factor = np.exp(self.part_per_deg * (lat - 40.0))
        grad = m.grad_ne_m3_km * factor[..., None]
        grad[..., 1] = m.ne_m3 * factor * self.part_per_deg / np.radians(1.0) / (RE_KM + alt)
        return MediumState(ne_m3=m.ne_m3 * factor, grad_ne_m3_km=grad, dne_dt_m3_s=m.dne_dt_m3_s, nu_hz=m.nu_hz, b_t=m.b_t)


def to(distance_km, azimuth_deg=60.0):
    """Receiver at a distance from the transmitter."""
    lat, lon = geo.destination(40.0, -80.0, azimuth_deg, distance_km)
    return {"rx_lat_deg": float(lat), "rx_lon_deg": float(lon)}


def with_es(background=None, foEs_hz=4e6, scale_km=0.3, height_km=105.0):
    """An F layer with a sporadic-E layer of the shape sech^2(z / scale) below it."""
    background = ChapmanLayer() if background is None else background
    es = SporadicELayer(40.0, -80.0, foEs_hz=foEs_hz, height_km=height_km, thickness_km=scale_km * SECH2_FWHM)
    return PerturbedMedium(background, [es])
