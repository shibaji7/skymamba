# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""One ionosphere, given as a table, sent through the solvers in one, two and three dimensions: they agree where they should."""

from functools import partial

import numpy as np
import pytest

from skymamba.contracts import Mode
from skymamba.ionosphere.analytic import ChapmanLayer
from skymamba.ionosphere.medium import GridMedium, ProfileMedium, SliceMedium
from skymamba.raytrace import magnetoionic, ray3d
from skymamba.raytrace.homing import home
from skymamba.raytrace.ray2d import trace_plane
from skymamba.raytrace.vertical import ionogram
from skymamba.sounding import muf
from skymamba.tools.geo import distance_km

from ..sounding.cases import QuasiParabolic, to
from ..sounding.quasi_parabolic import hop

AT = {"tx_lat_deg": 40.0, "tx_lon_deg": -80.0}
FIELD = (5e-6, 2e-5, -4e-5)
TRACERS = {
    Mode.ISOTROPIC: ray3d.trace,
    Mode.O: partial(magnetoionic.trace, mode=Mode.O),
    Mode.X: partial(magnetoionic.trace, mode=Mode.X),
}


def ends(rays):
    """Ground range, group path and phase path of each ray, ``(rays, 3)``."""
    assert all(r.landed for r in rays)
    return np.array(
        [[float(distance_km(40.0, -80.0, r.lat_deg[-1], r.lon_deg[-1])), r.group_path_km[-1], r.phase_path_km[-1]] for r in rays]
    )


@pytest.mark.parametrize("freq_hz", [2.5e6, 7e6])  # reflected by the E and by the F2 layer
def test_a_vertical_ray_is_the_ionogram(freq_hz):
    """1D = 2D = 3D for all three waves. With a field that is the same everywhere a vertical wave normal stays vertical."""
    alt = np.arange(80.0, 501.0, 2.0)
    layers = (
        ChapmanLayer(peak_ne_m3=1.2e11, peak_km=110.0, scale_km=8.0),
        ChapmanLayer(peak_ne_m3=8e11, peak_km=280.0, scale_km=45.0),
    )
    medium = ProfileMedium(alt, sum(a.state(0.0, 0.0, alt).ne_m3 for a in layers), b_enu_t=FIELD)
    echo = ionogram(medium, [freq_hz], modes=list(Mode), lat_deg=40.0, lon_deg=-80.0)
    (flat,) = trace_plane(medium, freq_hz, 90.0, 0.0, **AT)
    for mode, virtual, true in zip(echo.modes, echo.virtual_height_km[:, 0], echo.reflection_height_km[:, 0], strict=True):
        rays = [*TRACERS[mode](medium, freq_hz, 90.0, 0.0, **AT), *([flat] if mode is Mode.ISOTROPIC else [])]
        for ray in rays:
            assert ray.landed
            assert 0.5 * ray.group_path_km[-1] == pytest.approx(virtual, abs=1e-4)
            assert ray.meta["apex_km"] == pytest.approx(true, abs=1e-4)


def test_every_way_to_give_a_layer_gives_the_closed_form():
    """A quasi-parabolic layer as a formula, a profile, a slice and a grid, traced in the plane and in space.

    The tables have a level every km. All of them guess the density in the cell that holds the sharp base of the layer (`GridMedium` says
    so), so they agree with each other much better than with the closed form.
    """
    layer, elevation, azimuth = QuasiParabolic(top_km=600.0), np.array([12.0, 20.0, 28.0, 34.0, 36.0]), 70.0
    exact = np.array([hop(14e6, e, *layer.shape) for e in elevation])
    alt = np.arange(150.0, 451.0)
    ne = layer.state(0.0, 0.0, alt).ne_m3
    lat, lon, along = np.arange(30.0, 61.0, 5.0), np.arange(-90.0, -49.0, 5.0), np.arange(-250.0, 2300.0, 250.0)
    media = {
        "formula": layer,
        "profile": ProfileMedium(alt, ne),
        "slice": SliceMedium(40.0, -80.0, azimuth, along, alt, np.broadcast_to(ne, (along.size, alt.size))),
        "grid": GridMedium(lat, lon, alt, np.broadcast_to(ne, (lat.size, lon.size, alt.size))),
    }
    found = {
        (name, tracer.__name__): ends(tracer(medium, 14e6, elevation, azimuth, **AT))
        for name, medium in media.items()
        for tracer in (trace_plane, ray3d.trace)
    }
    for (name, _), got in found.items():
        assert np.abs(got[:, :2] - exact).max() < (1e-3 if name == "formula" else 0.05)
    tables = np.array([got for (name, _), got in found.items() if name != "formula"])
    assert np.ptp(tables, axis=0).max() < 2e-3


@pytest.mark.parametrize(("freq_hz", "elevation", "azimuth"), [(8e6, 40.0, 60.0), (12e6, 15.0, 200.0)])
def test_o_and_x_close_in_on_the_ray_without_a_field(freq_hz, elevation, azimuth):
    """To first order in B the index of O rises by as much as that of X falls.

    So the split of the two rays halves with the field, and the isotropic ray is halfway between them up to the second order.
    """
    (plain,) = ends(ray3d.trace(ChapmanLayer(), freq_hz, elevation, azimuth, **AT))
    split, off = [], []
    for part in (0.25, 0.125, 0.0625):
        medium = ChapmanLayer(b_enu_t=tuple(part * b for b in FIELD))
        o, x = (ends(TRACERS[mode](medium, freq_hz, elevation, azimuth, **AT))[0] for mode in (Mode.O, Mode.X))
        split.append(o - x)
        off.append(0.5 * (o + x) - plain)
    split, off = np.array(split), np.array(off)
    assert (split > 0.9).all()  # km: O goes farther, and is later
    np.testing.assert_allclose(split[:-1] / split[1:], 2.0, rtol=0.02)
    np.testing.assert_allclose(off[:-1] / off[1:], 4.0, rtol=0.02)


@pytest.mark.parametrize("distance", [1000.0, 2000.0])
def test_the_muf_of_the_plane_is_where_the_rays_in_space_end(distance):
    """`muf` works in the plane, `home` in space: just below the frequency there is a low and a high ray, just above there is none."""
    layer, places = QuasiParabolic(top_km=600.0), AT | to(distance)
    found = muf(layer, **places)
    low, high = home(layer, 0.9999 * found.freq_hz, **places)
    assert low.elevation_deg < found.elevation_deg < high.elevation_deg
    assert home(layer, 1.0001 * found.freq_hz, **places) == []
