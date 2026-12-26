# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Three dimensions: the magnetic field splits a wave in two, and pushes both rays out of the plane in which they were launched."""

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.contracts import Mode, RayPath
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.ionosphere.magnetic_field import IgrfField
from skymamba.ionosphere.medium import ProfileMedium
from skymamba.raytrace import magnetoionic, ray3d

FREQ_HZ, ELEVATION_DEG = 8.5e6, 75.0
AZIMUTHS_DEG = np.arange(0.0, 360.0, 30.0)
EAST = 3  # the ray at 90 degrees, shown in detail
LAT, LON = 40.0, -80.0
TX = {"tx_lat_deg": LAT, "tx_lon_deg": LON}


def along_and_left(ray: RayPath, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance along the launch direction, and distance to the left of it, km."""
    plane = plots.SectionPlane(lat_deg=LAT, lon_deg=LON, azimuth_deg=azimuth_deg, range_km=1000.0, top_km=300.0)
    along, right = plane.project(ray.lat_deg, ray.lon_deg)
    return along, -right


def main(folder: str | Path = ".") -> None:
    # the same layer at every place, so that only the magnetic field can push a ray sideways
    alt_km = np.arange(80.0, 601.0, 2.0)
    ne_m3 = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0).state(0.0, 0.0, alt_km).ne_m3
    field = IgrfField(dt.datetime(2024, 6, 1))
    medium = ProfileMedium(alt_km, ne_m3, b_enu_t=field)

    fans = {Mode.ISOTROPIC: ray3d.trace(medium, FREQ_HZ, ELEVATION_DEG, AZIMUTHS_DEG, **TX)}
    for mode in (Mode.O, Mode.X):
        fans[mode] = magnetoionic.trace(medium, FREQ_HZ, ELEVATION_DEG, AZIMUTHS_DEG, mode=mode, **TX)

    print("launched to the east  highest  lands at  to the north  group  ray to wave normal")
    print("                           km        km   most    end     km   largest angle, deg")
    for mode, fan in fans.items():
        along, north = along_and_left(fan[EAST], 90.0)
        angle = np.max(fan[EAST].meta.get("ray_normal_angle_deg", 0.0))
        numbers = f"{fan[EAST].meta['apex_km']:9.1f}{along[-1]:10.1f}{north[np.argmax(np.abs(north))]:7.1f}{north[-1]:7.1f}"
        print(f"{mode:20s}{numbers}{fan[EAST].group_path_km[-1]:7.1f}{angle:21.1f}")

    # a ray launched along the horizontal part of the field stays in its plane
    east_t, north_t, _ = field.vector_t(LAT, LON, 250.0)
    along_field = float(np.degrees(np.arctan2(east_t, north_t))) % 360.0
    print(f"launched along the field, azimuth {along_field:.1f} deg: largest distance from the plane")
    for mode in (Mode.O, Mode.X):
        ray = magnetoionic.trace_one(medium, FREQ_HZ, ELEVATION_DEG, along_field, mode=mode, **TX)
        print(f"{mode:20s}{np.abs(along_and_left(ray, along_field)[1]).max():5.2f} km")

    looks = {
        Mode.O: {"color": "#0072B2", "label": "O mode"},
        Mode.X: {"color": "#D55E00", "ls": (0, (4, 2)), "label": "X mode"},
        Mode.ISOTROPIC: {"color": "#009E73", "ls": (0, (1, 1.2)), "label": "no magnetic field"},
    }
    with plots.style("page"):
        fig = plt.figure(figsize=(7.2, 3.9), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0])
        seen_from_above, side = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1])
        behind = fig.add_subplot(grid[1, 1], sharex=side)
        for mode, look in looks.items():
            for azimuth, ray in zip(AZIMUTHS_DEG, fans[mode], strict=True):
                along, left = along_and_left(ray, azimuth)
                out = np.radians(azimuth)
                x, y = along * np.sin(out) - left * np.cos(out), along * np.cos(out) + left * np.sin(out)
                if mode is not Mode.ISOTROPIC:
                    seen_from_above.plot(x, y, **{**look, "label": None})
                    seen_from_above.plot(x[-1], y[-1], "o" if mode is Mode.O else "X", color=look["color"], mec="white", mew=0.5)
            ray = fans[mode][EAST]
            along, north = along_and_left(ray, 90.0)
            side.plot(along, ray.alt_km, **look)
            behind.plot(along, north, **look)
        turned = np.radians(along_field)
        seen_from_above.axline((0.0, 0.0), (np.sin(turned), np.cos(turned)), color="0.6", lw=0.8, zorder=0)
        tip = 200.0 * np.array([np.sin(turned), np.cos(turned)])
        seen_from_above.text(tip[0] - 7.0, tip[1], "along the field", color="0.4", ha="right", va="center")
        seen_from_above.plot(0.0, 0.0, "*", color="black", ms=8)
        seen_from_above.set(xlabel="East (km)", ylabel="North (km)", aspect="equal", xlim=(-215, 215), ylim=(-215, 215))
        seen_from_above.set_title("Twelve directions, from above")
        side.set(ylabel="Height (km)", ylim=(0.0, 330.0), xlim=(0.0, 195.0), title="The ray to the east, from the side")
        side.legend(frameon=False, loc="lower center")
        behind.set(xlabel="Distance to the east (km)", ylabel="To the north (km)")
        fig.align_ylabels([side, behind])
        fig.savefig(Path(folder) / "ox_rays_in_3d.png", dpi=150)


if __name__ == "__main__":
    main()
