# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""A patchy sporadic-E layer: rays that meet it, and the full-wave reflection of a level part of it."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.contracts import RayStatus
from skymamba.fullwave.layers1d import reflection_transmission
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer, WaveModulation
from skymamba.raytrace.ray2d import trace_plane

LAT, LON, AZIMUTH = 40.0, -80.0, 90.0


def main(folder: str | Path = ".") -> None:
    night = ChapmanLayer(peak_ne_m3=3e11, peak_km=320.0, scale_km=50.0)
    # clouds every 60 km along the azimuth of the layer: foEs goes from 0 to 7.1 MHz
    clouds = WaveModulation(amplitudes=[1.0], wavelengths_km=[60.0], directions_deg=[0.0])
    patchy = SporadicELayer(lat_deg=LAT, lon_deg=LON, foEs_hz=5e6, thickness_km=1.0, azimuth_deg=AZIMUTH, modulation=clouds)
    elevations = np.arange(15.0, 60.1, 1.0)
    rays = trace_plane(PerturbedMedium(night, [patchy]), 8e6, elevations, AZIMUTH, tx_lat_deg=LAT, tx_lon_deg=LON)

    by_es = [ray.landed and ray.meta["apex_km"] < 110.0 for ray in rays]
    print(f"{len(rays)} rays at 8 MHz, every degree from 15 to 60")
    print(f"  turned by sporadic E: {sum(by_es)}")
    print(f"  turned by the F layer: {sum(ray.landed for ray in rays) - sum(by_es)}")
    print(f"  escaped: {sum(ray.status is RayStatus.PENETRATED for ray in rays)}")
    print(f"  caught between the two layers: {sum(ray.status is RayStatus.MAX_LENGTH for ray in rays)}")
    print("elevations turned by sporadic E:", *[f"{e:.0f}" for e, hit in zip(elevations, by_es, strict=True) if hit])

    # full wave, straight up, for level layers with the same foEs and two thicknesses
    freqs_hz = np.linspace(4e6, 6e6, 21)
    power = {}
    print("part of the power reflected at vertical incidence, foEs 5 MHz")
    for thickness in (0.2, 1.0):
        level = SporadicELayer(lat_deg=LAT, lon_deg=LON, foEs_hz=5e6, thickness_km=thickness)
        z_km = np.linspace(105.0 - 5 * thickness, 105.0 + 5 * thickness, 801)
        ne_m3 = level.state(LAT, LON, z_km).added_ne_m3
        power[thickness] = reflection_transmission(1e3 * z_km, ne_m3, freqs_hz, incidence_deg=0.0).reflected_power
        at = {f: np.interp(f, freqs_hz, power[thickness]) for f in (4.5e6, 4.8e6, 5e6, 5.2e6, 5.5e6)}
        print(f"  {thickness} km thick: " + ", ".join(f"{p:.3f} at {f / 1e6:.1f} MHz" for f, p in at.items()))

    plane = plots.SectionPlane(LAT, LON, AZIMUTH, range_km=700.0, top_km=400.0, curved=False)
    with plots.style("page"):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.8), layout="constrained", width_ratios=[1.6, 1])
        plots.plot_section(plane, PerturbedMedium(night, [patchy]), rays=rays, ax=left)
        for (thickness, values), line in zip(power.items(), ("--", "-"), strict=True):
            right.plot(freqs_hz / 1e6, values, line, color="#0072B2", label=f"{thickness} km thick")
        right.axvline(5.0, color="0.6", lw=0.8)
        right.set(xlabel="Frequency (MHz)", ylabel="Reflected part of the power")
        right.legend(frameon=False)
        fig.savefig(Path(folder) / "sporadic_e.png", dpi=130)


if __name__ == "__main__":
    main()
