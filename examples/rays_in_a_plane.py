# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays of several elevations in a vertical plane through a Chapman layer."""

from pathlib import Path

from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.raytrace.ray2d import trace_plane
from skymamba.tools.geo import distance_km

TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
AZIMUTH_DEG = 45.0


def main(folder: str | Path = ".") -> None:
    # foF2 is 9 MHz
    layer = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0)
    rays = trace_plane(layer, 14e6, range(5, 56, 5), AZIMUTH_DEG, **TX)

    print("elevation  range  turning height  group path  end")
    print("      deg     km              km          km")
    for elevation, ray in zip(range(5, 56, 5), rays, strict=True):
        ground = float(distance_km(40.0, -80.0, ray.lat_deg[-1], ray.lon_deg[-1]))
        if ray.landed:
            print(f"{elevation:9d}{ground:7.0f}{ray.meta['apex_km']:16.0f}{ray.group_path_km[-1]:12.0f}  {ray.status}")
        else:
            print(f"{elevation:9d}{'-':>7s}{'-':>16s}{'-':>12s}  {ray.status}")

    plane = plots.SectionPlane(lat_deg=40.0, lon_deg=-80.0, azimuth_deg=AZIMUTH_DEG, range_km=2600.0, top_km=500.0)
    with plots.style("page"):
        ax = plots.plot_section(plane, layer, rays=rays)
        ax.figure.savefig(Path(folder) / "rays_in_a_plane.png", dpi=150)


if __name__ == "__main__":
    main()
