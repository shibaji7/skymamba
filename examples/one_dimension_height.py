# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""A wave that goes straight up: its refractive index, where it turns, and how much too high the echo seems to be."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ParabolicLayer
from skymamba.raytrace.vertical import ionogram
from skymamba.units import plasma_frequency_hz

SITE = {"lat_deg": 40.0, "lon_deg": -80.0}
FREQ_HZ = 7e6
BOTTOM_KM, HALF_KM = 200.0, 100.0


def closed_form(freq_hz: np.ndarray, critical_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """True and virtual height of reflection in a parabolic layer without a magnetic field."""
    ratio = freq_hz / critical_hz
    true = BOTTOM_KM + HALF_KM * (1.0 - np.sqrt(1.0 - ratio**2))
    return true, BOTTOM_KM + HALF_KM * ratio * np.arctanh(ratio)


def main(folder: str | Path = ".") -> None:
    # one field vector at all heights: 0.45 gauss, 63 degrees below the horizon to the north
    layer = ParabolicLayer(
        peak_ne_m3=1e12, peak_km=BOTTOM_KM + HALF_KM, half_thickness_km=HALF_KM, b_enu_t=(0.0, 2e-5, -4e-5), top_km=400.0
    )
    critical_hz = float(plasma_frequency_hz(1e12))
    freqs_hz = np.arange(1.0e6, critical_hz, 0.5e6)
    echo = ionogram(layer, freqs_hz, modes=list(Mode), **SITE)
    true = dict(zip(echo.modes, echo.reflection_height_km, strict=True))
    virtual = dict(zip(echo.modes, echo.virtual_height_km, strict=True))
    true_exact, virtual_exact = closed_form(freqs_hz, critical_hz)

    print("          no field: true and virtual height       O mode          X mode")
    print("     MHz       km       km  closed form       km      km      km      km")
    for i in range(2, freqs_hz.size, 2):
        cells = f"{true[Mode.ISOTROPIC][i]:9.2f}{virtual[Mode.ISOTROPIC][i]:9.2f}{virtual_exact[i]:13.2f}  "
        cells += "".join(f"{v[m][i]:8.2f}" for m in (Mode.O, Mode.X) for v in (true, virtual))
        print(f"{freqs_hz[i] / 1e6:8.1f}{cells}")
    worst = np.abs(virtual[Mode.ISOTROPIC] - virtual_exact).max(), np.abs(true[Mode.ISOTROPIC] - true_exact).max()
    print(f"largest difference from the closed form below 0.001 km: {max(worst) < 1e-3}")

    at = int(np.argmin(np.abs(freqs_hz - FREQ_HZ)))
    colors = {Mode.O: "#0072B2", Mode.X: "#D55E00", Mode.ISOTROPIC: "#009E73"}
    with plots.style("page"):
        fig, (left, middle, right) = plt.subplots(1, 3, layout="constrained", sharey=True, width_ratios=[1, 1.2, 1.7])
        plots.plot_density_profile(layer, **SITE, alt_km=np.linspace(180.0, 310.0, 400), quantity="plasma_frequency", ax=left)
        left.set_xlim(0.0, 10.0)
        left.axvline(FREQ_HZ / 1e6, color="0.6", lw=0.8)
        left.text(FREQ_HZ / 1e6, 303.0, "wave ", ha="right", color="0.4")
        for mode in (Mode.O, Mode.X):  # each up to the height where it turns
            up_km = 180.0 + (true[mode][at] - 180.0) * np.linspace(0.0, 1.0, 500) ** 0.2
            plots.plot_index_profile(layer, **SITE, alt_km=up_km, freq_hz=FREQ_HZ, modes=[mode], ax=middle)
            for ax in (left, middle):
                ax.axhline(true[mode][at], color=colors[mode], lw=0.6, ls=":")
        middle.legend(frameon=False, loc="upper right")
        middle.set_ylabel("")
        fine_hz = np.linspace(1e4, 0.9999 * critical_hz, 3000)
        right.axline((200.0, 200.0), slope=1.0, color="0.6", lw=0.8)
        turned = {"rotation": 45.0, "rotation_mode": "anchor", "transform_rotates_text": True}
        right.text(252.0, 255.0, "virtual = true height", color="0.4", **turned)
        right.plot(*closed_form(fine_hz, critical_hz)[::-1], color=colors[Mode.ISOTROPIC], label="no field, closed form")
        for mode, marker, label in ((Mode.ISOTROPIC, "s", "no field"), (Mode.O, "o", "O mode"), (Mode.X, "X", "X mode")):
            right.plot(virtual[mode], true[mode], marker, color=colors[mode], markeredgecolor="white", mew=0.4, label=label)
        right.set(xlabel="Virtual height of an echo from there (km)", xlim=(195.0, 400.0), ylim=(180.0, 310.0))
        right.legend(frameon=False, loc="lower right")
        fig.savefig(Path(folder) / "one_dimension_height.png", dpi=150)


if __name__ == "__main__":
    main()
