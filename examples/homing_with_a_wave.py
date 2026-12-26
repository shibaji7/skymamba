# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays that join two places while a travelling disturbance goes by, and their Doppler shift."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.constants import C_KM_S
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace.doppler import doppler_shift_hz
from skymamba.raytrace.homing import follow

FREQ_HZ = 10e6
PLACES = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0, "rx_lat_deg": 45.0, "rx_lon_deg": -72.0}
STEP_S = 120.0


def main(folder: str | Path = ".") -> None:
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
    # 10 % of the density, 300 km long, 30 minutes, going south-east across the path
    wave = TravellingWave(
        amplitude=0.1, wavelength_km=300.0, period_s=1800.0, lat_deg=42.5, lon_deg=-76.0, azimuth_deg=135.0, tilt_deg=30.0
    )
    medium = PerturbedMedium(layer, [wave])

    # `follow` searches the first time as `home` does and then follows each ray it found; there is one here, the low ray
    times = np.arange(0.0, 1801.0, STEP_S)
    fan = {"min_elevation_deg": 20.0, "max_elevation_deg": 36.0}
    low = follow(medium, FREQ_HZ, times, search_every=0, **PLACES, **fan)[0].rays
    shift = np.array([doppler_shift_hz(medium, link.ray) for link in low])

    # the same shift from the phase paths themselves: -(f/c) dP/dt between neighbouring times
    phase_path = np.array([link.ray.phase_path_km[-1] for link in low])
    from_paths = -FREQ_HZ / C_KM_S * np.diff(phase_path) / STEP_S

    print("time  elevation  azimuth  group path  Doppler shift")
    print(" min        deg      deg          km             Hz")
    for t, link, hz in list(zip(times, low, shift, strict=True))[::3]:
        print(f"{t / 60:4.0f}{link.elevation_deg:11.2f}{link.azimuth_deg:9.2f}{link.ray.group_path_km[-1]:12.1f}{hz:15.3f}")

    with plots.style("page"):
        fig, (left, right) = plt.subplots(1, 2, layout="constrained")
        left.plot(times / 60, [link.azimuth_deg for link in low], color="#0072B2")
        left.set(xlabel="Time (min)", ylabel="Launch azimuth (deg)")
        right.axhline(0.0, color="0.7", lw=0.6)
        right.plot(times / 60, shift, color="#0072B2", label="integral along the ray")
        right.plot((times[1:] + times[:-1]) / 120, from_paths, "o", color="#D55E00", label="change of the phase path")
        right.set(xlabel="Time (min)", ylabel="Doppler shift (Hz)")
        right.legend(frameon=False)
        fig.savefig(Path(folder) / "homing_with_a_wave.png", dpi=150)


if __name__ == "__main__":
    main()
