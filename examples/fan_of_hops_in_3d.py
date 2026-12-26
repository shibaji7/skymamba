# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""A fan of O rays over three hops, from Puerto Rico over the Atlantic, under a travelling disturbance."""

from functools import partial
from pathlib import Path

import numpy as np

from skymamba import plots, plots3d
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.parameters import load_parameters
from skymamba.raytrace.magnetoionic import trace_many
from skymamba.raytrace.multihop import multihop_each

START = {"tx_lat_deg": 18.3, "tx_lon_deg": -66.7}
FREQ_HZ, AZIMUTH, HOPS = 12e6, 10.0, 3
ELEVATIONS = np.arange(8.0, 38.0, 3.0)
COLORS = ("#0072B2", "#009E73", "#D55E00")


def main(folder: str | Path = ".") -> None:
    layer = ChapmanLayer(peak_ne_m3=1.2e12, peak_km=300.0, scale_km=50.0, b_enu_t=(-0.6e-5, 2.4e-5, -3.4e-5))
    wave = TravellingWave(
        amplitude=0.12, wavelength_km=500.0, period_s=2400.0, lat_deg=35.0, lon_deg=-60.0, azimuth_deg=120.0, tilt_deg=20.0
    )
    medium = PerturbedMedium(layer, [wave])

    n = len(ELEVATIONS)
    rays = multihop_each(
        partial(trace_many, mode=Mode.O), medium, [FREQ_HZ] * n, ELEVATIONS.tolist(), [AZIMUTH] * n, max_hops=[HOPS] * n, **START
    )

    view = plots3d.GlobeView(
        START["tx_lat_deg"],
        START["tx_lon_deg"],
        AZIMUTH,
        range_km=5800.0,
        top_km=420.0,
        width_km=2200.0,
        height_scale=3.0,
        look_down_deg=22.0,
    )
    print("elevation   landings along the path (km)   last one, to the right of the path (km)")
    for elevation, hops in zip(ELEVATIONS, rays, strict=True):
        places = [view.plane.project(h.lat_deg[-1], h.lon_deg[-1]) for h in hops if h.landed]
        print(f"{elevation:5.0f} deg" + "".join(f"{along:9.0f}" for along, _ in places) + f"{places[-1][1]:20.0f}")

    with plots.style("page"):
        ax = plots3d.plot_globe(view, medium, wall="back")
        for i, color in enumerate(COLORS):
            plots3d.plot_rays(view, [hops[i] for hops in rays if len(hops) > i], color=color, label=f"hop {i + 1}", ax=ax)
        ax.figure.savefig(Path(folder) / "fan_of_hops_in_3d.png", dpi=140)

    # the same scene to turn in a browser, on a coarse ground to keep the page small
    coarse = load_parameters(overrides={"globe_plot.ground_cells": 130})
    scene = plots3d.interactive_globe(view, medium, rays=[h for hops in rays for h in hops], wall="back", params=coarse)
    scene.write_html(Path(folder) / "fan_of_hops_in_3d.html", include_plotlyjs="cdn", default_height="90vh")


if __name__ == "__main__":
    main()
