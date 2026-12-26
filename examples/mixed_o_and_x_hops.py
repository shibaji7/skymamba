# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Two hops over the sea, with every way to be O or X on each: which of them carry the power, to the north and to the east."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.physics.ground import Ground, reflected_share
from skymamba.sounding import oblique_ionogram
from skymamba.tools.geo import destination

FREQ_HZ = 16e6
FIELD_T = (0.0, 2.2e-5, -4.4e-5)  # east, north, up: a dip of 63 degrees
WAYS = {"to the north": 0.0, "to the east": 90.0}
PATHS = {
    "O+O": {"color": "#0072B2", "marker": "o", "ms": 7},
    "X+X": {"color": "#D55E00", "marker": "^", "ms": 7},
    "O+X": {"color": "#009E73", "marker": "D", "ms": 9, "mfc": "white"},
    "X+O": {"color": "#7A3B9E", "marker": "x", "ms": 5, "mew": 1.6},
}


def o_becomes_x(elevation_deg: float, azimuth_deg: float) -> float:
    """Part of the reflected power of an O wave that leaves the sea as X."""
    e, a = np.radians([elevation_deg, azimuth_deg])
    down = [np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), -np.sin(e)]
    field = {"b_down_t": FIELD_T, "b_up_t": FIELD_T}
    to_o, to_x = (
        reflected_share(FREQ_HZ, down, [0, 0, 1], Ground.of("sea"), arrives=Mode.O, leaves=m, **field) for m in (Mode.O, Mode.X)
    )
    return to_x / (to_o + to_x)


def main(folder: str | Path = ".") -> None:
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=FIELD_T)
    with plots.style("page"):
        fig, axes = plt.subplot_mosaic(
            [["share", "to the north"], ["share", "to the east"]], figsize=(8.4, 4.6), layout="constrained"
        )
        elevation = np.linspace(1.0, 89.0, 177)
        for (way, azimuth), line in zip(WAYS.items(), ("-", (0, (4, 2))), strict=True):
            axes["share"].plot(elevation, [100 * o_becomes_x(e, azimuth) for e in elevation], color="0.15", ls=line, label=way)

            lat, lon = destination(35.0, -60.0, azimuth, 2600.0)
            path = {"tx_lat_deg": 35.0, "tx_lon_deg": -60.0, "rx_lat_deg": float(lat), "rx_lon_deg": float(lon)}
            table = oblique_ionogram(medium, FREQ_HZ, mode="both", hops=2, ground="sea", **path)
            print(f"{way}\n  waves  ray   elevation  group path  lost at the ground")
            for waves, look in PATHS.items():
                rays = table.where(waves=waves)
                axes[way].vlines(rays["group_path_km"], 32.0, rays["ground_loss_db"], color=look["color"], lw=1.2)
                axes[way].plot(rays["group_path_km"], rays["ground_loss_db"], ls="", label=waves, clip_on=False, zorder=3, **look)
                for i in range(len(rays)):
                    numbers = f"{rays['elevation_deg'][i]:7.1f} deg{rays['group_path_km'][i]:9.0f} km{rays['ground_loss_db'][i]:17.1f} dB"
                    print(f"  {waves:6s} {rays['branch'][i]:5s}{numbers}")
            axes[way].set(xlim=(2870.0, 3220.0), ylim=(32.0, -1.0), ylabel="Lost at the ground (dB)")
            axes[way].set_title(f"2600 km {way}", loc="left", fontsize="medium")
        axes["to the east"].set_xlabel("Group path (km)")
        for text, x in (("low rays", 2925.0), ("high rays", 3140.0)):
            axes["to the north"].annotate(text, (x, 29.0), color="0.3", ha="left", bbox={"fc": "white", "ec": "none", "pad": 1.0})
        fig.legend(*axes["to the east"].get_legend_handles_labels(), loc="outside upper right", ncols=4, frameon=False)
        axes["share"].set(
            xlabel="Elevation (deg)", ylabel="Part of an O wave that leaves the sea as X (%)", xlim=(0, 90), ylim=(0, 100)
        )
        axes["share"].legend(frameon=False)
        fig.savefig(Path(folder) / "mixed_o_and_x_hops.png", dpi=140)


if __name__ == "__main__":
    main()
