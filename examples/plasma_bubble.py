# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""An equatorial plasma bubble: HF rays across it, and scintillation of a VHF signal that comes down through it."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.bubble import PlasmaBubble
from skymamba.ionosphere.structures.irregularity import IrregularityField
from skymamba.raytrace.ray3d import trace
from skymamba.scintillation.plane import VerticalPlane
from skymamba.scintillation.propagation import propagate_cut


def main(folder: str | Path = ".") -> None:
    evening = ChapmanLayer(peak_ne_m3=1e12, peak_km=350.0, scale_km=50.0)
    bubble = PlasmaBubble(lon_deg=5.0, top_km=600.0, tilt_west_deg=20.0)
    walls = IrregularityField.in_bubble(bubble, seed=1, rms=0.2)

    # rays along the magnetic equator, through a bubble without small structure
    rays = trace(PerturbedMedium(evening, [bubble]), 15e6, np.arange(4.0, 41.0, 3.0), 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)
    without = trace(evening, 15e6, np.arange(4.0, 41.0, 3.0), 90.0, tx_lat_deg=0.0, tx_lon_deg=0.0)
    print("rays at 15 MHz that land:", sum(r.landed for r in rays), "with the bubble,", sum(r.landed for r in without), "without")

    # 160 km of the plane across the magnetic field, for waves that come straight down
    window = VerticalPlane(0.0, 5.0, 90.0, width_km=160.0, bottom_km=220.0, top_km=640.0, dx_km=0.05, dz_km=0.2)
    cut = window.sample(PerturbedMedium(evening, [bubble, walls]))
    ground = {freq_hz: propagate_cut(cut, freq_hz) for freq_hz in (250e6, 500e6)}
    for freq_hz, field in ground.items():
        print(f"S4 on the ground at {freq_hz / 1e6:.0f} MHz: {field.s4:.2f}")

    plane = plots.SectionPlane(lat_deg=0.0, lon_deg=0.0, azimuth_deg=90.0, range_km=2000.0, top_km=650.0)
    with plots.style("page"):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6.0), layout="constrained", height_ratios=[2, 1])
        plots.plot_section(plane, PerturbedMedium(evening, [bubble]), rays=rays, ax=top)
        vhf = ground[250e6]
        plots.plot_along_ground(vhf.x_km[vhf.usable], np.abs(vhf.usable_field_v_m) ** 2, ax=bottom)
        fig.savefig(Path(folder) / "plasma_bubble.png", dpi=110)


if __name__ == "__main__":
    main()
