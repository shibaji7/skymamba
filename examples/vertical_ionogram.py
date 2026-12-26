# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Ionogram of the O and X modes for an E and an F2 layer in a dipole field."""

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.ionosphere.magnetic_field import DipoleField
from skymamba.ionosphere.medium import ProfileMedium
from skymamba.raytrace.vertical import ionogram, layer_peaks

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}


def main(folder: str | Path = ".") -> None:
    # two Chapman layers, added on a grid of heights
    alt_km = np.arange(80.0, 601.0, 2.0)
    e_layer = ChapmanLayer(peak_ne_m3=1.2e11, peak_km=110.0, scale_km=8.0)
    f_layer = ChapmanLayer(peak_ne_m3=8e11, peak_km=280.0, scale_km=45.0)
    ne_m3 = sum(layer.state(0.0, 0.0, alt_km).ne_m3 for layer in (e_layer, f_layer))
    medium = ProfileMedium(alt_km, ne_m3, b_enu_t=DipoleField(dt.datetime(2024, 6, 1)))

    freqs_hz = np.arange(1.8e6, 10e6, 0.02e6)
    sounding = ionogram(medium, freqs_hz, **SITE)  # O and X

    for mode in (Mode.O, Mode.X):
        peaks = layer_peaks(medium, **SITE, mode=mode)
        found = ", ".join(f"{f / 1e6:.2f} MHz at {h:.0f} km" for h, f in zip(peaks.alt_km, peaks.critical_hz, strict=True))
        print(f"critical frequencies, {mode} mode: {found}")

    with plots.style("page"):
        fig, (left, right) = plt.subplots(1, 2, layout="constrained", sharey=True, width_ratios=[1, 2])
        plots.plot_density_profile(medium, SITE["lat_deg"], SITE["lon_deg"], alt_km, quantity="plasma_frequency", ax=left)
        heights = dict(zip(sounding.modes, sounding.virtual_height_km, strict=True))
        plots.plot_ionogram(freqs_hz, heights, max_height_km=600.0, ax=right)
        fig.savefig(Path(folder) / "vertical_ionogram.png", dpi=150)


if __name__ == "__main__":
    main()
