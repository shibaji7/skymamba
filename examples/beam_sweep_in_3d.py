# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Nine beams over three hops: O rays of one elevation in nine directions, under a travelling disturbance and without it."""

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
from skymamba.tools import geo

START = {"tx_lat_deg": 18.3, "tx_lon_deg": -66.7}  # Puerto Rico
FREQ_HZ, ELEVATION, HOPS = 12e6, 20.0, 3
MIDDLE = 10.0
AZIMUTHS = MIDDLE + np.arange(-24.0, 25.0, 6.0)
COLORS = ("#0072B2", "#009E73", "#D55E00")


def main(folder: str | Path = ".") -> None:
    layer = ChapmanLayer(peak_ne_m3=1.2e12, peak_km=300.0, scale_km=50.0, b_enu_t=(-0.6e-5, 2.4e-5, -3.4e-5))
    wave = TravellingWave(
        amplitude=0.12, wavelength_km=500.0, period_s=2400.0, lat_deg=35.0, lon_deg=-60.0, azimuth_deg=120.0, tilt_deg=20.0
    )
    medium = PerturbedMedium(layer, [wave])

    n = len(AZIMUTHS)
    beams, level = (
        multihop_each(
            partial(trace_many, mode=Mode.O), m, [FREQ_HZ] * n, [ELEVATION] * n, AZIMUTHS.tolist(), max_hops=[HOPS] * n, **START
        )
        for m in (medium, layer)
    )

    print("azimuth   third landing   without the disturbance   apart")
    for azimuth, *ends in zip(AZIMUTHS, beams, level, strict=True):
        (lat, lon), (lat0, lon0) = ((hops[-1].lat_deg[-1], hops[-1].lon_deg[-1]) for hops in ends)
        far, far0 = (geo.distance_km(START["tx_lat_deg"], START["tx_lon_deg"], *place) for place in ((lat, lon), (lat0, lon0)))
        print(f"{azimuth:5.0f} deg{far:10.0f} km{far0:20.0f} km{geo.distance_km(lat, lon, lat0, lon0):13.0f} km")

    view = plots3d.GlobeView(
        START["tx_lat_deg"],
        START["tx_lon_deg"],
        MIDDLE,
        range_km=4300.0,
        top_km=350.0,
        width_km=4000.0,
        height_scale=2.0,
        look_down_deg=38.0,
    )
    solid = load_parameters(overrides={"globe_plot.behind_part": 1.0})  # the wall is behind all rays: none is drawn paler
    with plots.style("page"):
        ax = plots3d.plot_globe(view, medium, wall="back")
        for i, color in enumerate(COLORS):
            plots3d.plot_rays(
                view, [hops[i] for hops in beams if len(hops) > i], color=color, label=f"hop {i + 1}", ax=ax, params=solid
            )
        ax.figure.savefig(Path(folder) / "beam_sweep_in_3d.png", dpi=140)


if __name__ == "__main__":
    main()
