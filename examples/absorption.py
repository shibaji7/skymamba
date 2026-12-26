# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption on the day side: collected along oblique rays, and on a map of vertical echoes."""

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.absorption import absorption_along_ray, absorption_map
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.medium import GridMedium
from skymamba.physics.collision import mono_energetic_from_pressure_hz
from skymamba.raytrace.ray2d import trace_plane
from skymamba.tools.geo import distance_km

NOON = (10.0, -75.0)  # where the Sun is overhead


def day_side() -> GridMedium:
    """D and E layers that follow the Sun, an F layer that does not, and collisions that fall with the pressure."""
    lat, lon, alt = np.arange(-40.0, 71.0, 5.0), np.arange(-160.0, 11.0, 5.0), np.arange(60.0, 501.0, 2.0)
    zenith_deg = np.degrees(distance_km(*NOON, lat[:, None], lon[None, :]) / 6371.0)
    sun = np.sqrt(np.maximum(np.cos(np.radians(zenith_deg)), 1e-3))[..., None]

    def layer(peak_ne_m3: float, peak_km: float, scale_km: float) -> np.ndarray:
        return ChapmanLayer(peak_ne_m3=peak_ne_m3, peak_km=peak_km, scale_km=scale_km).state(0.0, 0.0, alt).ne_m3

    ne_m3 = sun * (layer(1.5e9, 82.0, 7.0) + layer(1.5e11, 110.0, 8.0)) + layer(1e12, 300.0, 50.0)
    pressure_pa = 5.2 * np.exp(-(alt - 70.0) / 6.0)
    nu_hz = 2.5 * mono_energetic_from_pressure_hz(pressure_pa)  # a medium holds the momentum-transfer frequency
    return GridMedium(lat, lon, alt, ne_m3, nu_hz=nu_hz, b_enu_t=DipoleField(dt.datetime(2024, 3, 20)))


def main(folder: str | Path = ".") -> None:
    medium = day_side()

    print("one hop at 20 deg elevation, towards the west")
    print("frequency  isotropic      O      X")
    print("      MHz         dB     dB     dB")
    for freq_hz in (10e6, 14e6, 18e6):
        (ray,) = trace_plane(medium, freq_hz, 20.0, 270.0, tx_lat_deg=30.0, tx_lon_deg=-50.0)
        loss = [absorption_along_ray(medium, ray, mode=mode, model="sen_wyller").total_db for mode in Mode]
        print(f"{freq_hz / 1e6:9.0f}{loss[0]:11.2f}{loss[1]:7.2f}{loss[2]:7.2f}")

    rays = trace_plane(medium, 14e6, [10.0, 15.0, 20.0, 25.0], 270.0, tx_lat_deg=30.0, tx_lon_deg=-50.0)
    losses = [absorption_along_ray(medium, ray, model="sen_wyller").cumulative_db for ray in rays]
    print("largest loss of a 5 MHz echo from straight above, up and down")
    lats, lons = np.arange(-30.0, 61.0, 5.0), np.arange(-145.0, 1.0, 10.0)
    echoes = {
        m: absorption_map(medium, 5e6, lats, lons, mode=m, model="sen_wyller", two_way=True) for m in (Mode.ISOTROPIC, Mode.O)
    }
    for mode, echo in echoes.items():
        _, i, j = np.unravel_index(np.nanargmax(echo.total_db), echo.total_db.shape)
        print(f"  {mode}: {echo.total_db.max():.1f} dB at latitude {lats[i]:.0f}, longitude {lons[j]:.0f}")

    plane = plots.SectionPlane(lat_deg=30.0, lon_deg=-50.0, azimuth_deg=270.0, range_km=2200.0, top_km=400.0)
    with plots.style("page"):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 7.0), layout="constrained")
        plots.plot_section(plane, medium, rays=rays, color_by=losses, color_label="Absorption at 14 MHz (dB)", ax=top)
        plots.plot_absorption_map(echoes[Mode.O], ax=bottom)
        fig.savefig(Path(folder) / "absorption.png", dpi=130)


if __name__ == "__main__":
    main()
