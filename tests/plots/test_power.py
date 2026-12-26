# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Power in the scene over the round Earth: every colour is in its place and has its value."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from skymamba import plots, plots3d
from skymamba.constants import RE_KM
from skymamba.errors import InputError
from skymamba.parameters import load_parameters
from skymamba.tools import geo

VIEW = plots3d.GlobeView(35.0, -100.0, 60.0, 1000.0, 300.0, width_km=400.0)
FEW = load_parameters(overrides={"globe_plot.ground_cells": 40, "power_plot.pixels": 400})
S, H, W = np.linspace(0.0, 1000.0, 51), np.linspace(0.0, 300.0, 31), np.linspace(-200.0, 200.0, 41)


def picture(ax):
    """The last image drawn: x and y of its pixels, and their colours."""
    image = ax.images[-1]
    left, right, low, high = image.get_extent()
    rgba = np.asarray(image.get_array())
    x = left + (np.arange(rgba.shape[1]) + 0.5) * (right - left) / rgba.shape[1]
    y = low + (np.arange(rgba.shape[0]) + 0.5) * (high - low) / rgba.shape[0]
    return x, y, rgba


def at(ax, x, y):
    """Colour of the pixel nearest to each place."""
    px, py, rgba = picture(ax)
    return rgba[np.abs(py - np.reshape(y, (-1, 1))).argmin(axis=1), np.abs(px - np.reshape(x, (-1, 1))).argmin(axis=1)]


@pytest.mark.parametrize("look", [{}, {"look_down_deg": 60.0, "turn_deg": 130.0, "height_scale": 1.0}])
def test_places_seen_in_the_drawing(look):
    """`on_ground` and `on_wall` are the inverse of `xy`."""
    view = plots3d.GlobeView(35.0, -100.0, 60.0, 1000.0, 300.0, **look)
    s, w = np.meshgrid([1.0, 400.0, 999.0], [-190.0, 0.0, 190.0])
    assert np.allclose(view.on_ground(*view.xy(*view.places(s, w))), [s, w], atol=1e-6)
    s, h = np.meshgrid([1.0, 400.0, 999.0], [0.5, 150.0, 300.0])
    assert np.allclose(view.on_wall(*view.xy(*view.places(s), h)), [s, h], atol=1e-6)


def test_the_earth_hides_and_the_edge_of_the_wall():
    far = plots3d.GlobeView(0.0, 0.0, 90.0, 6000.0, 300.0, look_down_deg=5.0, turn_deg=0.0)
    assert np.isnan(far.on_ground(0.0, 2 * RE_KM)[0])
    with pytest.raises(InputError, match="from its edge"):
        plots3d.GlobeView(0.0, 0.0, 90.0, 1000.0, 300.0, look_down_deg=90.0, turn_deg=0.0).on_wall(0.0, 0.0)


@pytest.mark.parametrize("where", ["wall", "ground"])
def test_colours_have_the_values(where):
    """A power that is linear in dB over the path, in a grey scale: every place has its grey."""
    ax = plots3d.plot_globe(VIEW, params=FEW)
    other = H if where == "wall" else W
    db = np.broadcast_to(-20.0 + 20.0 * S / 1000.0, (other.size, S.size))
    draw = plots3d.plot_power_on_wall if where == "wall" else plots3d.plot_power_on_ground
    draw(VIEW, S, other, db, zero="a test", limits=(-40.0, 0.0), lines_db=(), cmap="gray", ax=ax, params=FEW)
    s, v = (
        g.ravel() for g in np.meshgrid([100.0, 500.0, 900.0], [40.0, 150.0, 250.0] if where == "wall" else [-150.0, 0.0, 150.0])
    )
    lat, lon = VIEW.places(s, 0.0 if where == "wall" else v)
    rgba = at(ax, *VIEW.xy(lat, lon, v if where == "wall" else 0.0))
    assert np.allclose(rgba[:, 0], 0.5 + 0.5 * s / 1000.0, atol=0.01)
    assert np.allclose(rgba[:, 3], 1.0)


def test_weak_power_fades_and_unknown_power_is_not_drawn():
    ax = plots3d.plot_globe(VIEW, params=FEW)
    db = np.zeros((H.size, S.size))
    db[:, S > 200] = -36.0  # half of the 8 dB over which the colour comes in
    db[:, S > 400] = -np.inf
    db[:, S > 600] = np.nan
    db[:, S > 800] = 30.0
    plots3d.plot_power_on_wall(VIEW, S, H, db, zero="a test", ax=ax, params=FEW)
    lat, lon = VIEW.places(np.array([100.0, 300.0, 500.0, 700.0, 900.0]))
    rgba = at(ax, *VIEW.xy(lat, lon, 150.0))
    assert np.allclose(rgba[:, 3], [1.0, 0.5, 0.0, 0.0, 1.0], atol=0.01)
    assert np.allclose(rgba[4], rgba[0])  # above the end of the colours


def test_power_between_points_is_the_mean_of_the_power_not_of_the_decibels():
    ax = plots3d.plot_globe(VIEW, params=FEW)
    db = np.tile([0.0, -np.inf], (2, 1))
    plots3d.plot_power_on_wall(
        VIEW, [0.0, 1000.0], [0.0, 300.0], db, zero="a test", limits=(-10.0, 0.0), lines_db=(), cmap="gray", ax=ax, params=FEW
    )
    lat, lon = VIEW.places(np.array([500.0]))
    assert at(ax, *VIEW.xy(lat, lon, 150.0))[0, 0] == pytest.approx(1.0 + 0.1 * 10 * np.log10(0.5), abs=0.01)


def test_lines_of_equal_power_are_where_the_power_is():
    ax = plots3d.plot_globe(VIEW, params=FEW)
    before = len(ax.collections)
    fine = np.linspace(0.0, 1000.0, 501)
    plots3d.plot_power_on_ground(VIEW, fine, W, np.broadcast_to(-0.04 * fine, (W.size, 501)), zero="a test", ax=ax, params=FEW)
    lines = ax.collections[before]
    assert list(lines.levels) == [-30.0, -20.0, -10.0]
    for level, path in zip(lines.levels, lines.get_paths(), strict=True):
        along, _ = VIEW.on_ground(*path.vertices.T)
        assert np.allclose(along, -25.0 * level, atol=4.0)


def test_a_beam_gets_wider_with_distance():
    ax = plots3d.plot_globe(VIEW, params=FEW)
    plots3d.plot_beam_on_ground(VIEW, S, np.zeros(S.size), beam_deg=20.0, zero="a test", ax=ax)
    x, y, rgba = picture(ax)
    s, w = VIEW.on_ground(x, y[:, None])
    lat, lon = VIEW.places(s, w)
    away, towards = geo.distance_km(35.0, -100.0, lat, lon), geo.azimuth_deg(35.0, -100.0, lat, lon)
    inside = (np.abs((towards - 60.0 + 180.0) % 360.0 - 180.0) < 10.0) & (away < 1000.0)
    known = (s > 5.0) & (s < 995.0) & (np.abs(away - 1000.0) > 5.0)
    assert (inside == (rgba[..., 3] > 0))[known].mean() > 0.998


def test_the_zero_is_named():
    ax = plots3d.plot_globe(VIEW, params=FEW)
    plots3d.plot_power_on_wall(VIEW, S, H, np.zeros((H.size, S.size)), zero="1 µV/m", ax=ax, params=FEW)
    assert [a.get_xlabel() for a in ax.child_axes] == ["Power (dB); 0 is 1 µV/m"]
    plots3d.plot_beam_on_ground(VIEW, S, np.zeros(S.size), beam_deg=3.0, zero="1 µV/m", colorbar=False, ax=ax, params=FEW)
    assert len(ax.child_axes) == 1
    with pytest.raises(InputError, match="what 0 dB is"):
        plots3d.plot_power_on_wall(VIEW, S, H, np.zeros((H.size, S.size)), zero=" ", ax=ax)


def test_what_is_refused():
    ax, flat = plots3d.plot_globe(VIEW, params=FEW), np.zeros((H.size, S.size))
    for change, words in (
        ({"power_db": flat.T}, "shape"),
        ({"power_db": flat + np.inf}, "infinity"),
        ({"range_km": S[::-1]}, "increas"),
        ({"range_km": S + 2000.0}, "outside the wall"),
        ({"limits": (0.0, -10.0)}, "weaker first"),
    ):
        given = {"range_km": S, "alt_km": H, "power_db": flat, "zero": "a test", **change}
        with pytest.raises(InputError, match=words):
            plots3d.plot_power_on_wall(VIEW, ax=ax, **given)
    with pytest.raises(InputError, match="outside the ground"):
        plots3d.plot_power_on_ground(VIEW, S, W + 1000.0, np.zeros((W.size, S.size)), zero="a test", ax=ax)
    with pytest.raises(InputError, match="beam_deg"):
        plots3d.plot_beam_on_ground(VIEW, S, np.zeros(S.size), beam_deg=0.0, zero="a test", ax=ax)


def test_the_curve_below():
    _, ax = plt.subplots()
    plots.plot_along_ground(S, {"one": -40.0 + 0.0 * S, "two": -20.0 + 0.0 * S}, kind="power_db", label="Power (dB)", ax=ax)
    assert ax.get_ylim()[1] < 0.0 and ax.get_ylabel() == "Power (dB)"
    with pytest.raises(InputError, match="what 0 dB is"):
        plots.plot_along_ground(S, -S, kind="power_db", ax=ax)


def test_power_in_a_browser():
    pytest.importorskip("plotly")
    wall, ground = np.add.outer(-0.1 * H, 0.0 * S), np.add.outer(0.0 * W, -0.05 * S)
    figure = plots3d.interactive_globe(
        VIEW, power_on_wall=(S, H, wall), power_on_ground=(S, W, ground), zero="a test", power_limits_db=(-20.0, 0.0), params=FEW
    )
    named = {t.name: t for t in figure.data if t.name}
    up, flat = named["power above the path"], named["power on the ground"]
    assert up.colorbar.title.text.replace("<br>", " ") == "Power (dB); 0 is a test" and up.showscale and not flat.showscale
    # a point is at its height above the sphere, heights scaled, and it is left out below the weakest power
    radius = np.sqrt(np.asarray(up.x) ** 2 + np.asarray(up.y) ** 2 + (np.asarray(up.z) + RE_KM) ** 2)
    shown = wall >= -20.0
    assert (np.isfinite(radius) == shown).all()
    height = np.broadcast_to(H[:, None], wall.shape)
    assert np.allclose(radius[shown], (RE_KM + VIEW.height_scale * height)[shown], atol=0.05)
    assert np.allclose(np.asarray(flat.surfacecolor), ground, atol=0.01)
    assert np.allclose(np.asarray(flat.customdata)[..., 1], np.broadcast_to(W[:, None], ground.shape), atol=0.01)
    assert "power on the ground" not in {t.name for t in plots3d.interactive_globe(VIEW, params=FEW).data}
    with pytest.raises(InputError, match="what 0 dB is"):
        plots3d.interactive_globe(VIEW, power_on_wall=(S, H, wall), params=FEW)
