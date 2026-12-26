# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Three hops from day into night: every hop is longer than the one before, and a travelling wave turns the ray off its course."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.medium import GridMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace import ray3d
from skymamba.raytrace.multihop import ground_reflection, multihop

FREQ_HZ, ELEVATION_DEG, AZIMUTH_DEG = 14e6, 18.0, 90.0
TX = {"tx_lat_deg": 0.0, "tx_lon_deg": 0.0}
DAY = {"peak_ne_m3": 1.5e12, "peak_km": 280.0, "scale_km": 45.0}


def evening() -> GridMedium:
    """Towards the east the density falls to a half, and the peak rises by 40 km."""
    lat, lon, alt = np.arange(-20.0, 21.0, 5.0), np.arange(-10.0, 61.0, 2.0), np.arange(80.0, 601.0, 4.0)
    late = 0.5 * (1.0 + np.tanh((lon[:, None] - 25.0) / 10.0))  # 0 in the west, 1 in the east
    z = (alt - DAY["peak_km"] - 40.0 * late) / DAY["scale_km"]
    ne_m3 = DAY["peak_ne_m3"] * (1.0 - 0.5 * late) * np.exp(0.5 * (1.0 - z - np.exp(-z)))
    return GridMedium(lat, lon, alt, np.broadcast_to(ne_m3, (lat.size, lon.size, alt.size)))


def main(folder: str | Path = ".") -> None:
    night_falls = evening()
    # 10 % of the density, 400 km between crests, nearly at right angles to the path
    wave = TravellingWave(
        amplitude=0.1, wavelength_km=400.0, period_s=2400.0, lat_deg=0.0, lon_deg=20.0, azimuth_deg=160.0, tilt_deg=30.0
    )
    media = {
        "the same everywhere": ChapmanLayer(**DAY),
        "evening": night_falls,
        "evening and wave": PerturbedMedium(night_falls, [wave]),
    }
    plane = plots.SectionPlane(lat_deg=0.0, lon_deg=0.0, azimuth_deg=AZIMUTH_DEG, range_km=4200.0, top_km=400.0, curved=False)

    paths, elevations = {}, {}
    print("                     hop  lands at  to the left  highest  elevation  azimuth  group path")
    print("                                km           km       km        deg      deg          km")
    for name, medium in media.items():
        hops = multihop(ray3d.trace_one, medium, FREQ_HZ, ELEVATION_DEG, AZIMUTH_DEG, **TX, max_hops=3)
        paths[name], elevations[name] = hops, [ELEVATION_DEG]
        for hop in hops:
            along, right = plane.project(hop.lat_deg, hop.lon_deg)
            elevation, azimuth = ground_reflection(hop, AZIMUTH_DEG)  # the next hop leaves in this direction
            elevations[name].append(elevation)
            numbers = f"{along[-1]:10.0f}{round(-float(right[-1]), 1) + 0.0:13.1f}{hop.meta['apex_km']:9.0f}{elevation:11.1f}{azimuth:9.1f}"
            print(f"{name:20s}{hop.meta['hop']:4d}{numbers}{hop.group_path_km[-1]:12.0f}")

    looks = {
        "the same everywhere": {"color": "#009E73", "ls": (0, (1, 1.2)), "marker": "s"},
        "evening": {"color": "black", "marker": "v"},
        "evening and wave": {"color": "#D55E00", "ls": (0, (4, 2)), "marker": "o"},
    }
    with plots.style("page"):
        fig = plt.figure(figsize=(7.2, 4.8), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], width_ratios=[1.4, 1.0])
        ax = plots.plot_section(plane, night_falls, ax=fig.add_subplot(grid[0, :]))
        left, right = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
        for name, look in looks.items():
            ends = np.cumsum([hop.alt_km.size for hop in paths[name]]) - 1
            lat, lon, alt = (np.concatenate([getattr(h, k) for h in paths[name]]) for k in ("lat_deg", "lon_deg", "alt_km"))
            along, to_right = plane.project(lat, lon)
            style = {**look, "markevery": ends.tolist(), "clip_on": False, "zorder": 4}
            if name != "evening and wave":
                ax.plot(*plane.xy(along, alt), **style)
            left.plot(along, -to_right, label=name, **style)
            right.plot(elevations[name], **{**look, "ls": look.get("ls", "-")})
        left.set(xlabel="Ground range (km)", ylabel="To the left of the plane (km)", xlim=(0.0, 4200.0))
        left.legend(frameon=False)
        right.set(xlabel="Reflections at the ground", ylabel="Elevation (deg)", xticks=range(4))
        fig.savefig(Path(folder) / "several_hops.png", dpi=150)


if __name__ == "__main__":
    main()
