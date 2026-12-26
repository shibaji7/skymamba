# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Two dimensions: where the rays of a fan land, the low and the high ray, and the skip distance, against a closed form."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skymamba import plots
from skymamba.constants import RE_KM
from skymamba.contracts import ThinLayer
from skymamba.ionosphere.analytic import LayeredMedium
from skymamba.raytrace.homing import home
from skymamba.raytrace.ray2d import trace_plane
from skymamba.sounding import skip_distance
from skymamba.tools.geo import destination, distance_km
from skymamba.units import plasma_frequency_hz

FREQ_HZ, AZIMUTH_DEG, DISTANCE_KM = 14e6, 60.0, 1500.0
TX = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}


@dataclass(frozen=True, kw_only=True)
class QuasiParabolicLayer(LayeredMedium):
    """``ne = peak (1 - ((r - rm)/ym)^2 (rb/r)^2)`` above its base rb, with r the distance from the centre of the Earth."""

    peak_ne_m3: float = 1e12
    peak_km: float = 300.0
    half_km: float = 100.0

    def profile(self, alt_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Density and its derivative with height."""
        rm, rb, r = RE_KM + self.peak_km, RE_KM + self.peak_km - self.half_km, RE_KM + alt_km
        u = (r - rm) / self.half_km * rb / r
        inside = (r > rb) & (u < 1.0)
        slope = -2.0 * self.peak_ne_m3 * u * rb * rm / (self.half_km * r**2)
        return np.where(inside, self.peak_ne_m3 * (1.0 - u**2), 0.0), np.where(inside, slope, 0.0)

    def thin_layers(self) -> tuple[ThinLayer, ...]:
        """The heights of the layer, so that no ray steps over its base."""
        return (ThinLayer(self.peak_km - self.half_km, self.peak_km + self.half_km, self.half_km),)

    def hop(self, freq_hz: float, elevation_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ground range and group path in closed form (Croft and Hoogasian 1968, Radio Science 3, 69); NaN if the ray goes through."""
        rm, rb, el = RE_KM + self.peak_km, RE_KM + self.peak_km - self.half_km, np.radians(elevation_deg)
        a, x_peak = RE_KM * np.cos(el), float(plasma_frequency_hz(self.peak_ne_m3)) ** 2 / freq_hz**2
        q = x_peak * (rb / self.half_km) ** 2
        # inside the layer (r n)^2 - a^2 = A r^2 + B r + C
        A, B, C = 1.0 - x_peak + q, -2.0 * rm * q, q * rm**2 - a**2
        with np.errstate(invalid="ignore"):
            root, at_base = np.sqrt(B**2 - 4.0 * A * C), np.sqrt(rb**2 - a**2)
            angle = np.arccos(a / rb) - el
            angle += a / np.sqrt(C) * np.log((2.0 * np.sqrt(C) * at_base / rb + 2.0 * C / rb + B) / root)
            inside = -at_base / A - B / (2.0 * A**1.5) * np.log(root / np.abs(2.0 * np.sqrt(A) * at_base + 2.0 * A * rb + B))
        return 2.0 * RE_KM * angle, 2.0 * (at_base - RE_KM * np.sin(el) + inside)


def main(folder: str | Path = ".") -> None:
    layer = QuasiParabolicLayer(top_km=500.0)
    elevation = np.concatenate([np.arange(4.0, 36.0, 2.0), [36.0, 36.25, 36.5, 36.54, 38.0]])
    rays = trace_plane(layer, FREQ_HZ, elevation, AZIMUTH_DEG, **TX)
    ground = np.array([float(distance_km(40.0, -80.0, r.lat_deg[-1], r.lon_deg[-1])) if r.landed else np.nan for r in rays])
    group = np.array([r.group_path_km[-1] if r.landed else np.nan for r in rays])
    ground_exact, group_exact = layer.hop(FREQ_HZ, elevation)

    print("elevation  range  closed form  group path  closed form")
    print("      deg     km           km          km           km")
    for row in list(zip(elevation, ground, ground_exact, group, group_exact, strict=True))[1::3]:
        print("{:9.2f}{:7.1f}{:13.1f}{:12.1f}{:13.1f}".format(*row))
    worst = max(np.nanmax(np.abs(ground - ground_exact)), np.nanmax(np.abs(group - group_exact)))
    print(f"largest difference below 0.01 km: {worst < 0.01}")

    skip = skip_distance(layer, FREQ_HZ, AZIMUTH_DEG, **TX)
    fine = np.linspace(4.0, 40.0, 200001)
    ground_fine, group_fine = layer.hop(FREQ_HZ, fine)
    nearest = int(np.nanargmin(ground_fine))
    print(f"skip distance {skip.distance_km:.1f} km at {skip.elevation_deg:.1f} deg, ", end="")
    print(f"closed form {ground_fine[nearest]:.1f} km at {fine[nearest]:.1f} deg")

    receiver = destination(40.0, -80.0, AZIMUTH_DEG, DISTANCE_KM)
    low, high = home(layer, FREQ_HZ, **TX, rx_lat_deg=float(receiver[0]), rx_lon_deg=float(receiver[1]))
    for name, link in (("low", low), ("high", high)):
        print(f"{name} ray to {DISTANCE_KM:.0f} km: {link.elevation_deg:.2f} deg, group path {link.ray.group_path_km[-1]:.1f} km")

    plane = plots.SectionPlane(lat_deg=40.0, lon_deg=-80.0, azimuth_deg=AZIMUTH_DEG, range_km=1600.0, top_km=350.0)
    with plots.style("page"):
        fig = plt.figure(figsize=(7.2, 5.6), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
        through = trace_plane(layer, FREQ_HZ, 39.0, AZIMUTH_DEG, **TX)
        ax = plots.plot_section(plane, layer, ax=fig.add_subplot(grid[0, :]))
        plots.plot_rays(plane, [low.ray, skip.ray, high.ray, *through], legend=False, ax=ax)
        names = (
            ("low ray", 1000.0, 208.0),
            ("high ray", 750.0, 275.0),
            ("goes through", 330.0, 335.0),
            ("skip ray", 720.0, 95.0),
        )
        for name, range_km, height_km in names:
            color = "white" if height_km > 250.0 else "black"
            ax.text(*map(float, plane.xy(range_km, height_km)), name, ha="center", va="center", color=color)
        ax.text(*map(float, plane.xy(0.5 * skip.distance_km, 15.0)), "skip zone: nothing lands here", ha="center")

        left = fig.add_subplot(grid[1, 0])
        right = fig.add_subplot(grid[1, 1])
        is_high = elevation > skip.elevation_deg
        for ax, exact, traced in ((left, ground_fine, ground), (right, group_fine, group)):
            ax.plot(fine, exact, color="0.35", lw=0.9, label="closed form")
            ax.plot(elevation[~is_high], traced[~is_high], "o", color="#0072B2", label="low rays")
            ax.plot(elevation[is_high], traced[is_high], "^", color="#D55E00", label="high rays")
            ax.axvline(skip.elevation_deg, color="0.6", lw=0.8, ls=":")
            ax.set(xlabel="Elevation (deg)", xlim=(3.0, 40.0), ylim=(800.0, 2700.0))
        left.axhline(skip.distance_km, color="0.6", lw=0.8, ls=":")
        left.text(4.0, skip.distance_km - 20.0, f"skip distance {skip.distance_km:.0f} km", va="top")
        left.axhline(DISTANCE_KM, color="0.8", lw=0.8)
        left.text(16.0, DISTANCE_KM + 20.0, "two rays land at 1500 km", color="0.4")
        left.set_ylabel("Ground range (km)")
        right.set_ylabel("Group path (km)")
        right.legend(frameon=False)
        fig.savefig(Path(folder) / "skip_distance_in_2d.png", dpi=150)


if __name__ == "__main__":
    main()
