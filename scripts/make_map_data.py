#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Make src/skymamba/data/land_50m.npz, the land and lakes behind `skymamba.tools.land`, from files of Natural Earth.

python scripts/make_map_data.py FOLDER     with ne_50m_land.shp and ne_50m_lakes.shp, from https://www.naturalearthdata.com

Only needed for a new release of Natural Earth. The outlines are stored as differences of whole numbers, in steps of 1/180 degree (0.6 km).
"""

from __future__ import annotations

import struct
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

STEPS_PER_DEG = 180
MIN_LAKE_KM2 = 300.0  # smaller lakes are not seen in a drawing of a radio path
POLYGON, HEADER, RECORD_HEADER = 5, 100, 8


def rings(path: Path) -> list[np.ndarray]:
    """Closed outlines (longitude, latitude) of a shapefile of polygons."""
    data, at, found = path.read_bytes(), HEADER, []
    while at < len(data):
        length = 2 * struct.unpack(">i", data[at + 4 : at + 8])[0]
        record = data[at + RECORD_HEADER : at + RECORD_HEADER + length]
        if struct.unpack("<i", record[:4])[0] == POLYGON:
            parts, points = struct.unpack("<2i", record[36:44])
            starts = [*struct.unpack(f"<{parts}i", record[44 : 44 + 4 * parts]), points]
            xy = np.frombuffer(record, "<f8", 2 * points, 44 + 4 * parts).reshape(-1, 2)
            found += [xy[a:b] for a, b in pairwise(starts)]
        at += RECORD_HEADER + length
    return found


def area_km2(ring: np.ndarray) -> float:
    """Area of a small outline, always positive."""
    x, y = 111.2 * ring[:, 0] * np.cos(np.radians(ring[:, 1].mean())), 111.2 * ring[:, 1]
    return float(abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))


def main(folder: Path) -> None:
    """Read the two files and write the data of the package."""
    kept = {
        "land": rings(folder / "ne_50m_land.shp"),
        "lakes": [r for r in rings(folder / "ne_50m_lakes.shp") if area_km2(r) >= MIN_LAKE_KM2],
    }
    arrays = {}
    for name, outlines in kept.items():
        whole = [np.round(r * STEPS_PER_DEG).astype(np.int32) for r in outlines]
        arrays[f"{name}_counts"] = np.array([len(r) for r in whole], dtype=np.int32)
        # differences are small, so they compress well; the first is from (0, 0)
        arrays[f"{name}_steps"] = np.diff(np.concatenate(whole), axis=0, prepend=np.zeros((1, 2), dtype=np.int32)).T
    target = Path(__file__).parents[1] / "src" / "skymamba" / "data" / "land_50m.npz"
    np.savez_compressed(target, steps_per_deg=STEPS_PER_DEG, **arrays)
    print(f"{target.name}: {sum(map(len, kept['land']))} + {sum(map(len, kept['lakes']))} points, {target.stat().st_size} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
