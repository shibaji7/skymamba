# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays over the round Earth in three dimensions, pushed sideways by a travelling disturbance."""

from pathlib import Path

import numpy as np

from skymamba import plots, plots3d
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.parameters import load_parameters
from skymamba.raytrace.ray3d import trace
from skymamba.tools import geo

FREQ_HZ = 11e6
START = {"tx_lat_deg": 38.9, "tx_lon_deg": -99.4}  # Kansas
AZIMUTH = 45.0


def main(folder: str | Path = ".") -> None:
    # 20 % of the density and 350 km from crest to crest, going south, so at an angle to the path
    layer = ChapmanLayer(peak_ne_m3=1.1e12, peak_km=300.0, scale_km=50.0)
    wave = TravellingWave(
        amplitude=0.2, wavelength_km=350.0, period_s=1800.0, lat_deg=45.0, lon_deg=-85.0, azimuth_deg=180.0, tilt_deg=20.0
    )
    medium = PerturbedMedium(layer, [wave])

    fan = trace(medium, FREQ_HZ, np.arange(8.0, 56.0, 2.0), AZIMUTH, **START)
    beam = trace(medium, FREQ_HZ, 14.0, AZIMUTH + np.arange(-15.0, 16.0, 5.0), **START)

    view = plots3d.GlobeView(START["tx_lat_deg"], START["tx_lon_deg"], AZIMUTH, range_km=2600.0, top_km=500.0, width_km=2000.0)
    print("elevation  range   to the right of the path")
    print("      deg     km                         km")
    for elevation, ray in list(zip(np.arange(8.0, 56.0, 2.0), fan, strict=True))[::4]:
        if ray.landed:
            along, right = view.plane.project(ray.lat_deg[-1], ray.lon_deg[-1])
            print(f"{elevation:9.0f}{along:7.0f}{right:27.1f}")

    # the sector that the beams of a radar can cover
    edge_lat, edge_lon = geo.destination(START["tx_lat_deg"], START["tx_lon_deg"], AZIMUTH + np.linspace(-26.0, 26.0, 40), 2300.0)
    sector = (
        [START["tx_lat_deg"], *edge_lat, START["tx_lat_deg"]],
        [START["tx_lon_deg"], *edge_lon, START["tx_lon_deg"]],
    )

    with plots.style("page"):
        ax = plots3d.plot_globe(view, medium, wall="back")
        plots3d.plot_surface(view, medium, 7.5e6, width_km=900.0, ax=ax)
        plots3d.plot_line(view, *sector, label="field of view", ax=ax)
        plots3d.plot_rays(view, fan, ax=ax)
        plots3d.plot_rays(view, beam, color="#7a2600", label="one elevation", ax=ax)
        ax.figure.savefig(Path(folder) / "rays_over_the_earth.png", dpi=140)

    # the same scene to turn in a browser, on a coarse ground to keep the page small
    coarse = load_parameters(overrides={"globe_plot.ground_cells": 130, "globe_plot.surface_cells": 80})
    scene = plots3d.interactive_globe(
        view, medium, rays=[*fan, *beam], surface_hz=7.5e6, wall="back", lines=[("field of view", *sector)], params=coarse
    )
    scene.write_html(Path(folder) / "rays_over_the_earth.html", include_plotlyjs="cdn", default_height="90vh")


if __name__ == "__main__":
    main()
