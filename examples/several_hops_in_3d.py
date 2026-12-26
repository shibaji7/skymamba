# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""One launch over the round Earth, O or X on each of two hops: four rays that land in four places."""

import itertools
from functools import partial
from pathlib import Path

from skymamba import plots, plots3d
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.parameters import load_parameters
from skymamba.raytrace.magnetoionic import trace
from skymamba.raytrace.multihop import ground_loss_db, multihop

START = {"tx_lat_deg": 18.3, "tx_lon_deg": -66.7}  # Puerto Rico
FREQ_HZ, ELEVATION, AZIMUTH = 12e6, 44.0, 10.0
FIRST = {Mode.O: "#0072B2", Mode.X: "#D55E00"}
COLORS = {"O+O": "#0072B2", "O+X": "#009E73", "X+O": "#7A3B9E", "X+X": "#D55E00"}


def main(folder: str | Path = ".") -> None:
    layer = ChapmanLayer(peak_ne_m3=1.2e12, peak_km=300.0, scale_km=50.0, b_enu_t=(-0.6e-5, 2.4e-5, -3.4e-5))
    wave = TravellingWave(
        amplitude=0.12, wavelength_km=500.0, period_s=2400.0, lat_deg=35.0, lon_deg=-60.0, azimuth_deg=120.0, tilt_deg=20.0
    )
    medium = PerturbedMedium(layer, [wave])

    view = plots3d.GlobeView(
        START["tx_lat_deg"],
        START["tx_lon_deg"],
        AZIMUTH,
        range_km=1600.0,
        top_km=380.0,
        width_km=600.0,
        height_scale=1.2,
        look_down_deg=40.0,
    )
    solid = load_parameters(overrides={"globe_plot.behind_part": 1.0})  # the wall is behind all rays: none is drawn paler
    print("waves   lands at   to the right of the path   lost at the sea")
    with plots.style("page"):
        ax = plots3d.plot_globe(view, medium, wall="back")
        for waves in itertools.product(FIRST, repeat=2):
            hops = multihop([partial(trace, mode=w) for w in waves], medium, FREQ_HZ, ELEVATION, AZIMUTH, max_hops=2, **START)
            name, end = "+".join(waves), hops[-1]
            along, right = view.plane.project(end.lat_deg[-1], end.lon_deg[-1])
            print(f"{name}{along:9.0f} km{right:20.0f} km{ground_loss_db(medium, hops, 'sea'):22.1f} dB")
            if waves[0] is waves[1]:
                plots3d.plot_rays(view, hops[0], color=FIRST[waves[0]], label=f"first hop, {waves[0]}", ax=ax, params=solid)
            plots3d.plot_rays(view, hops[1], color=COLORS[name], label=name, ax=ax, params=solid)
        ax.figure.savefig(Path(folder) / "several_hops_in_3d.png", dpi=140)


if __name__ == "__main__":
    main()
