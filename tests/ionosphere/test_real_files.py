# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The readers on real model output, which is too large to ship.

Set ``SKYMAMBA_MODEL_DATA`` to a folder with these files (the layout of the author's archive); a test whose files are not there is skipped.
"""

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pytest

from skymamba.constants import KB_J_K
from skymamba.errors import ValidityWarning
from skymamba.ionosphere.models.gemini import read_gemini
from skymamba.ionosphere.models.gitm import read_gitm
from skymamba.ionosphere.models.sami import read_sami
from skymamba.ionosphere.models.waccm import read_waccm
from skymamba.ionosphere.models.wamipe import read_wamipe
from skymamba.tools.geo import distance_km

pytestmark = pytest.mark.slow
ROOT = Path(os.environ.get("SKYMAMBA_MODEL_DATA", "not-set"))


def real(*names):
    paths = [ROOT / n for n in names]
    if not all(p.exists() for p in paths):
        pytest.skip(f"no {names[0]} (SKYMAMBA_MODEL_DATA)")
    return paths


def densest(grid):
    i = np.unravel_index(np.nanargmax(grid.ne_m3), grid.ne_m3.shape)
    return grid.ne_m3[i], grid.lat_deg[i[1]], grid.lon_deg[i[2]], grid.alt_km[i[3]]


def assert_dayside_f_layer(grid, hour):
    """The densest point is an F layer in the sunlit low latitudes: catches units, swapped axes and wrong times."""
    ne, lat, lon, alt = densest(grid)
    local = (hour + lon / 15) % 24
    assert 5e11 < ne < 6e12 and abs(lat) < 35 and 200 < alt < 450 and 10 < local < 24, (ne, lat, lon, alt, local)


def test_sami():
    (f,) = real("SAMI3/20240408/eclipse_2024_apr78.nc")
    when = dt.datetime(2024, 4, 8, 18, 2)
    g = read_sami(f, dt.datetime(2024, 4, 7), (when, when))
    assert_dayside_f_layer(g.at(when), 18)
    m = g.region((20, 50), (-110, -70)).at(when).to_medium()
    ne = m.state(35, -90, [80, 100, 250]).ne_m3
    assert ne[0] == 0 and 1e10 < ne[1] < 2e11 < ne[2]


def test_waccm():
    (f,) = real("WACCM/20170821/ECL_1100_0100_all.nc")
    when = dt.datetime(2017, 8, 21, 18, 2)
    g = read_waccm(f, when, (when, when))
    assert_dayside_f_layer(g, 18)
    import netCDF4

    with netCDF4.Dataset(f) as d:  # the file's own O+ density (cm^-3) checks the conversion from mixing ratio
        step = np.flatnonzero(d["time"][:] == 18 * 3600)[0]
        ratio, t, density = (np.asarray(d[n][step, :60], dtype=float) for n in ("Op", "T", "OpDens"))
        ours = ratio * np.asarray(d["lev"][:60], dtype=float)[:, None, None] * 100 / (KB_J_K * t)
    dense = density > 1e3
    off = ours[dense] / (density[dense] * 1e6) - 1
    assert abs(np.median(off)) < 1e-3 and np.quantile(np.abs(off), 0.99) < 0.01
    last = read_waccm(f, when, (dt.datetime(2017, 8, 21, 23, 57), dt.datetime(2017, 8, 22)))
    assert last.time_s.tolist() == [86100, 86400]


def test_gitm_netcdf():
    (f,) = real("GITM/20211204/result_202112_base-001.nc")
    when = dt.datetime(2021, 12, 4, 7, 30, 30)
    with pytest.warns(ValidityWarning, match="metres"):
        g = read_gitm(f, (when, when))
    assert_dayside_f_layer(g, 7.5)


def test_gitm_save():
    (f,) = real("GITM/20231014/231014_083500.sav")
    g = read_gitm(f)
    assert_dayside_f_layer(g, 8.6)
    assert g.lat_deg[0] == pytest.approx(-88.75) and g.lon_deg[-1] == pytest.approx(357.5)


def test_wamipe():
    (f,) = real("WAM/20231014/ipe.20231014_140000.nc")
    g = read_wamipe(f)
    assert_dayside_f_layer(g, 14)
    low = np.flatnonzero(g.alt_km == 110)[0]
    assert np.nanmean(g.neutrals["n2_m3"][..., low]) == pytest.approx(
        1.5e18, rel=0.4
    )  # U.S. Standard Atmosphere 1976 at 110 km: 1.641e18


def nearest_points(lat, lon, alt, ne, grid, lines):
    """Relative difference between grid values and the closest model point to each, for the closest ones."""
    out = []
    for i in np.linspace(0, len(grid.lat_deg) - 1, lines).astype(int):
        for j in np.linspace(0, len(grid.lon_deg) - 1, lines).astype(int):
            for k in range(0, len(grid.alt_km), 4):
                d = np.hypot(distance_km(grid.lat_deg[i], grid.lon_deg[j], lat, lon), alt - grid.alt_km[k])
                n = np.argmin(d)
                out.append((d[n], grid.ne_m3[0, i, j, k] / ne[n] - 1))
    return np.array(out)


def test_gemini_flat_files():
    h5py = pytest.importorskip("h5py")
    grid_file, f = real("GEMINI3D/20160708/coordinates.mat", "GEMINI3D/20160708/20160708_06600.000000.mat")
    g = read_gemini(f, grid_file, np.arange(35, 41, 1.0), np.arange(-106, -100, 1.0), np.arange(80, 480, 10.0))
    assert g.start == dt.datetime(2016, 7, 8, 1, 50) and np.isfinite(g.ne_m3).all()
    assert 200 < densest(g)[3] < 450
    with h5py.File(grid_file) as c, h5py.File(f) as d:
        lat, lon, alt, ne = (np.asarray(x[0, ::7], dtype=float) for x in (c["glat"], c["glon"], c["galt"], d["nsall"]))
    near = nearest_points(lat, lon, alt / 1000, ne, g, 3)
    close = near[near[:, 0] < 8.0]
    assert len(close) > 20 and np.median(np.abs(close[:, 1])) < 0.1
