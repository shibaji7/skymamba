# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Rays and absorption in an ionosphere from a model: IRI with MSIS, or a SAMI3 file.

python examples/model_ionosphere.py                # PyIRI and MSIS: extras "models" and "msis"
python examples/model_ionosphere.py my_sami3.nc    # your own SAMI3 file; set WHEN and the start of the run
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np

from skymamba import plots
from skymamba.absorption import absorption_along_ray
from skymamba.ionosphere.collisions import with_collisions
from skymamba.ionosphere.magnetic_field import IgrfField
from skymamba.ionosphere.medium import GridMedium
from skymamba.ionosphere.models.common import ModelGrid
from skymamba.ionosphere.models.iri import iri_grid
from skymamba.ionosphere.models.msis import add_msis
from skymamba.ionosphere.models.sami import read_sami
from skymamba.physics.collision import electron_ion_hz, electron_neutral_hz
from skymamba.raytrace.ray3d import trace

WHEN = dt.datetime(2024, 4, 8, 18, 0)


def from_iri() -> ModelGrid:
    # give the 12-month mean of F10.7
    return iri_grid([WHEN], np.arange(24.0, 51.0, 2.0), np.arange(-106.0, -73.0, 2.0), np.arange(64.0, 601.0, 4.0), f107=150.0)


def from_sami(file: str) -> ModelGrid:
    # the file does not say when the run starts; only the steps around the time are read
    grid = read_sami(file, start=dt.datetime(2024, 4, 7), period=(WHEN, WHEN))
    return grid.at(WHEN).region(lat_deg=(24.0, 50.0), lon_deg=(-106.0, -74.0), alt_km=(64.0, 600.0))


def with_neutrals(grid: ModelGrid) -> GridMedium:
    # solar flux of the day before, its 81-day mean, and Ap: look them up for your date
    grid = add_msis(grid, f107=125.0, f107a=160.0, ap=5.0)
    return with_collisions(grid, electron_neutral_hz, electron_ion_hz).to_medium(b_enu_t=IgrfField(WHEN))


def main(folder: str | Path = ".", file: str | None = None) -> None:
    grid = from_iri() if file is None else from_sami(file)
    medium = with_neutrals(grid)
    elevations = [10.0, 15.0, 20.0, 25.0, 30.0]
    rays = trace(medium, 14e6, elevations, 60.0, tx_lat_deg=32.0, tx_lon_deg=-100.0)

    print(f"{grid.source}, {WHEN:%Y-%m-%d %H:%M} UTC, 14 MHz")
    print("elevation  end        turning height  absorption")
    print("      deg                         km          dB")
    for elevation, ray in zip(elevations, rays, strict=True):
        loss = absorption_along_ray(medium, ray, model="sen_wyller")
        print(f"{elevation:9.0f}  {ray.status:12s}{ray.meta['apex_km']:13.0f}{loss.total_db:12.1f}")

    plane = plots.SectionPlane(lat_deg=32.0, lon_deg=-100.0, azimuth_deg=60.0, range_km=2000.0, top_km=500.0)
    with plots.style("page"):
        ax = plots.plot_section(plane, medium, rays=rays)
        ax.figure.savefig(Path(folder) / "model_ionosphere.png", dpi=150)


if __name__ == "__main__":
    main(file=sys.argv[1] if len(sys.argv) > 1 else None)
