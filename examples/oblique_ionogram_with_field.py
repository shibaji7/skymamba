# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Oblique ionogram and maximum usable frequency of the O and X waves over a path of 1000 km, and without the magnetic field."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.sounding import muf, oblique_ionogram
from skymamba.tools.geo import destination

WAVES = {
    "isotropic": {"color": "0.45", "ls": ":", "marker": "s", "label": "no field"},
    "O": {"color": "#0072B2", "ls": "-", "marker": "o", "label": "O wave"},
    "X": {"color": "#D55E00", "ls": (0, (4, 2)), "marker": "^", "label": "X wave"},
}


def main(folder: str | Path = ".") -> None:
    medium = ChapmanLayer(peak_ne_m3=1e12, peak_km=300.0, scale_km=50.0, b_enu_t=(0.0, 2.2e-5, -4.4e-5))
    lat, lon = destination(35.0, -105.0, 0.0, 1000.0)  # to the north
    path = {"tx_lat_deg": 35.0, "tx_lon_deg": -105.0, "rx_lat_deg": float(lat), "rx_lon_deg": float(lon)}

    with plots.style("page"):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
        print("wave          MUF  elevation  group path at the MUF")
        for mode, look in WAVES.items():
            best = muf(medium, mode=mode, **path)
            print(f"{mode:10s}{best.freq_hz / 1e6:6.2f} MHz{best.elevation_deg:7.1f} deg{best.group_path_km:13.0f} km")
            freqs_hz = [8e6, 10e6, *(best.freq_hz * np.array([0.8, 0.88, 0.94, 0.975, 0.995]))]
            table = oblique_ionogram(medium, freqs_hz, mode=mode, **path)
            low, high = table.where(branch="low"), table.where(branch="high")
            # along the low rays, over the nose, and back along the high rays
            freq = np.concatenate([low["freq_hz"], [best.freq_hz], high["freq_hz"][::-1]]) / 1e6
            group = np.concatenate([low["group_path_km"], [best.group_path_km], high["group_path_km"][::-1]])
            ax.plot(freq, group, ms=5, **look)
        ax.annotate("high rays", (13.3, 1470.0), color="0.3")
        ax.annotate("low rays", (9.0, 1090.0), color="0.3")
        ax.set(xlabel="Frequency (MHz)", ylabel="Group path (km)", ylim=(1050.0, 1900.0))
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(Path(folder) / "oblique_ionogram_with_field.png", dpi=150)


if __name__ == "__main__":
    main()
