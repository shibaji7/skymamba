# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The round Earth in three dimensions: positions against geometry, and what is drawn."""

import os
import subprocess
import sys

import numpy as np
import pytest
from matplotlib import pyplot as plt

from skymamba import plots, plots3d
from skymamba.constants import RE_KM
from skymamba.contracts import Mode, RayPath, RayStatus
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.parameters import load_parameters
from skymamba.tools import geo
from skymamba.units import plasma_frequency_hz

VIEW = plots3d.GlobeView(35.0, -100.0, 60.0, 2000.0, 600.0)
LAYER = ChapmanLayer(peak_ne_m3=1.0e12, peak_km=300.0, scale_km=50.0, top_km=700.0)
FEW = load_parameters(overrides={"globe_plot.ground_cells": 40, "globe_plot.surface_cells": 20, "section_plot.range_cells": 20})


def view(**changes):
    given = {"lat_deg": 35.0, "lon_deg": -100.0, "azimuth_deg": 60.0, "range_km": 2000.0, "top_km": 600.0, **changes}
    return plots3d.GlobeView(**given)


def ray(range_km, right_km, alt_km, status=RayStatus.GROUND):
    lat, lon = VIEW.places(range_km, right_km)
    h = np.broadcast_to(np.asarray(alt_km, float), lat.shape)
    up, s = np.tile([0.0, 0.0, 1.0], (lat.size, 1)), np.arange(lat.size, dtype=float)
    return RayPath(10e6, Mode.O, status, lat, lon, h, up, s, 1.1 * s, 0.9 * s)


def test_places_are_the_inverse_of_project():
    s, w = np.meshgrid([0.0, 700.0, 2000.0], [-600.0, 0.0, 600.0])
    back = VIEW.plane.project(*VIEW.places(s, w))
    assert np.allclose(back[0], s, atol=1e-8) and np.allclose(back[1], w, atol=1e-8)
    assert np.allclose(VIEW.places(700.0), geo.destination(35.0, -100.0, 60.0, 700.0), atol=1e-10)


def test_from_straight_above():
    """Then the drawing is the orthographic map projection: R sin of the distance from the middle, whatever the height scale."""
    above = view(look_down_deg=90.0, turn_deg=0.0)
    lat, lon = above.places(np.array([0.0, 1000.0, 2000.0]))
    x, y = above.xy(lat, lon)
    assert np.allclose(x, RE_KM * np.sin((np.array([0.0, 1000.0, 2000.0]) - 1000.0) / RE_KM), atol=1e-6) and np.allclose(
        y, 0.0, atol=1e-6
    )
    x, y = above.xy(*above.places(1000.0, 500.0))  # the right of the path is towards the reader
    assert x == pytest.approx(0.0, abs=1e-6) and y == pytest.approx(-RE_KM * np.sin(500.0 / RE_KM))


def test_heights_from_the_side():
    """In the middle, a height h stands h times the scale times the cosine of the look-down angle above the ground."""
    lat, lon = VIEW.places(1000.0)
    x, y = VIEW.xy(lat, lon, [0.0, 400.0])
    assert np.allclose(x, 0.0, atol=1e-9)
    assert np.allclose(y, [0.0, 400.0 * 2.0 * np.cos(np.radians(25.0))], atol=1e-9)


def test_the_flat_section_is_the_view_from_the_side():
    """At a grazing angle and true height the wall is the curved section of `plots.SectionPlane`."""
    low = view(look_down_deg=1e-6, turn_deg=0.0, height_scale=1.0)
    s, h = np.meshgrid([100.0, 900.0, 1900.0], [150.0, 500.0])
    assert np.allclose(low.xy(*low.places(s), h), VIEW.plane.xy(s, h), atol=1e-3)


def test_from_the_other_side_left_and_right_are_swapped():
    lat, lon = VIEW.places([0.0, 2000.0])
    assert np.diff(VIEW.xy(lat, lon)[0]) > 0.0 > np.diff(view(turn_deg=180.0).xy(lat, lon)[0])


def test_what_is_behind_the_earth_is_hidden():
    lat, lon = VIEW.places(1000.0)
    opposite = (-lat, lon + 180.0)
    assert np.isnan(VIEW.xy(*opposite)).all() and np.isnan(VIEW.xy(*opposite, 100.0)).all()
    assert np.isfinite(VIEW.xy(lat, lon)).all()
    # the horizon seen from the side: a point beyond it is seen if it is high enough, R / cos(d) - R
    side = view(look_down_deg=1e-6, turn_deg=0.0, height_scale=1.0)
    beyond = side.places(1000.0, -1000.0)
    needed = RE_KM / np.cos(1000.0 / RE_KM) - RE_KM
    assert np.isnan(side.xy(*beyond, needed - 1.0)[0]) and np.isfinite(side.xy(*beyond, needed + 1.0)[0])


@pytest.mark.parametrize(
    "wrong",
    [
        {"width_km": 0.0},
        {"height_scale": -1.0},
        {"look_down_deg": 0.0},
        {"look_down_deg": 100.0},
        {"turn_deg": 90.0},
        {"range_km": -1.0},
        {"lat_deg": 91.0},
        {"turn_deg": np.nan},
    ],
)
def test_wrong_views_are_refused(wrong):
    with pytest.raises(InputError):
        view(**wrong)


def test_the_height_of_a_surface():
    """In a level Chapman layer: the height where the density, found by bisection, is that of the frequency."""
    freq = 7e6
    s, height = plots3d.surface_height_km(VIEW, LAYER, freq, [-300.0, 0.0, 300.0], params=FEW)
    assert height.shape == (3, 21) and s[-1] == 2000.0
    low, high = 100.0, 300.0
    for _ in range(50):
        middle = 0.5 * (low + high)
        reached = plasma_frequency_hz(LAYER.state(35.0, -100.0, middle).ne_m3) >= freq
        low, high = (low, middle) if reached else (middle, high)
    assert np.allclose(height, high, atol=0.1)


def test_a_thin_layer_is_a_surface_too():
    """Sporadic E of 1 km thickness is thinner than the steps in height, and is declared."""
    medium = PerturbedMedium(LAYER, [SporadicELayer(lat_deg=35.0, lon_deg=-100.0, foEs_hz=6e6, height_km=106.3)])
    _, height = plots3d.surface_height_km(VIEW, medium, 5e6, [0.0], params=FEW)
    assert np.all(np.abs(height - 106.3) < 3.0)


def test_a_wave_shows_in_the_surface():
    """The crests are one wavelength apart."""
    wave = TravellingWave(
        amplitude=0.1, wavelength_km=500.0, period_s=1800.0, lat_deg=35.0, lon_deg=-100.0, azimuth_deg=60.0, tilt_deg=0.0
    )
    s, height = plots3d.surface_height_km(VIEW, PerturbedMedium(LAYER, [wave]), 7e6, [0.0])
    crests = s[1:-1][(height[0, 1:-1] > height[0, :-2]) & (height[0, 1:-1] >= height[0, 2:])]
    assert np.allclose(np.diff(crests), 500.0, atol=30.0)


def test_a_frequency_that_is_never_reached():
    ax = plots3d.plot_globe(VIEW, LAYER, params=FEW)
    assert np.isnan(plots3d.surface_height_km(VIEW, LAYER, 20e6, [0.0], params=FEW)[1]).all()
    with pytest.raises(InputError, match="does not reach 20 MHz"):
        plots3d.plot_surface(VIEW, LAYER, 20e6, ax=ax, params=FEW)
    with pytest.raises(InputError, match="freq_hz"):
        plots3d.surface_height_km(VIEW, LAYER, 0.0, [0.0])


@pytest.mark.parametrize("wall", ["path", "back"])
def test_everything_is_inside_the_drawing(wall):
    ax = plots3d.plot_globe(VIEW, LAYER, wall=wall, params=FEW)
    (left, right), (low, high) = ax.get_xlim(), ax.get_ylim()
    right_km = -750.0 if wall == "back" else 0.0
    x, y = VIEW.xy(*VIEW.places([0.0, 1000.0, 2000.0], right_km), 600.0)
    assert (x >= left).all() and (x <= right).all() and (y >= low).all() and (y <= high + 1e-6).all()
    assert "×2" in ax.get_xlabel()
    assert "×" not in plots3d.plot_globe(view(height_scale=1.0), params=FEW).get_xlabel()


def test_rays_are_drawn_where_they_are():
    path = ray(np.linspace(0.0, 1000.0, 5), 0.0, [0.0, 200.0, 300.0, 200.0, 0.0])
    ax = plots3d.plot_globe(VIEW, rays=path, params=FEW)
    expected = np.stack(VIEW.xy(path.lat_deg, path.lon_deg, path.alt_km))
    drawn = [np.stack(line.get_data()) for line in ax.lines if len(line.get_xdata()) == 5]
    assert any(np.allclose(d, expected) for d in drawn)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["landed (1)"]


def test_a_ray_behind_the_wall_is_paler():
    behind, front = ray([0.0, 500.0, 900.0], -200.0, 100.0), ray([0.0, 500.0, 900.0], 200.0, 100.0)
    for seen_from, pale in ((VIEW, behind), (view(turn_deg=180.0), front)):
        ax = plots3d.plot_globe(seen_from, rays=[behind, front], params=FEW)
        paler = [line for line in ax.lines if line.get_alpha() == 0.4]
        assert len(paler) == 1
        assert np.allclose(np.stack(paler[0].get_data()), np.stack(seen_from.xy(pale.lat_deg, pale.lon_deg, pale.alt_km)))


def test_colors_along_rays_and_groups():
    path = ray(np.linspace(0.0, 1000.0, 5), 0.0, [0.0, 200.0, 300.0, 200.0, 0.0])
    ax = plots3d.plot_globe(VIEW, LAYER, rays=[path], color_by="group_path", params=FEW)
    bars = [c for c in ax.child_axes if c.get_xlabel()]
    assert [c.get_xlabel() for c in bars] == ["Plasma frequency (MHz)", "Group path (km)"]
    ax.figure.canvas.draw()
    first, second = (c.get_window_extent() for c in bars)
    assert abs(first.y0 - second.y0) < 0.5 and first.x1 < second.x0  # side by side
    plots3d.plot_rays(VIEW, path, color="white", label="second radar", ax=ax)
    assert "second radar: landed (1)" in [t.get_text() for t in ax.get_legend().get_texts()]
    with pytest.raises(InputError, match="either"):
        plots3d.plot_rays(VIEW, path, color="white", color_by="group_path", ax=ax)


def test_a_line_follows_the_ground():
    """Two places far apart are joined by the great circle, whose points are all on the ground."""
    lat, lon = plots3d.globe.along_the_ground([35.0, 40.0], [-100.0, -80.0])
    along = geo.distance_km(35.0, -100.0, lat, lon)
    assert np.all(np.diff(along) > 0.0) and np.diff(along).max() <= 50.0
    assert np.allclose(along + geo.distance_km(lat, lon, 40.0, -80.0), geo.distance_km(35.0, -100.0, 40.0, -80.0), atol=1e-6)
    ax = plots3d.plot_globe(VIEW, params=FEW)
    before = len(ax.lines)
    plots3d.plot_line(VIEW, [35.0, 40.0], [-100.0, -80.0], label="link", ax=ax)
    plots3d.plot_line(VIEW, [36.0], [-90.0], marker="o", ax=ax)
    plots3d.plot_line(VIEW, [-35.0], [80.0], marker="o", ax=ax)  # not on this part of the ground
    x = [np.asarray(line.get_xdata()) for line in ax.lines[before:]]
    assert x[0].size == lat.size and np.isfinite(x[1]).all() and np.isnan(x[2]).all()


def test_values_on_the_ground():
    """The value of a linear function is found between the points of the grid, across the date line too."""
    pacific = view(lat_deg=0.0, lon_deg=175.0, azimuth_deg=90.0)
    ax = plots3d.plot_globe(pacific, params=FEW)
    before = len(ax.collections)
    lat, lon = np.linspace(-20.0, 20.0, 5), np.array([170.0, 175.0, 180.0, -175.0, -170.0, -165.0, -150.0])
    plots3d.plot_map(
        pacific, lat, lon, np.broadcast_to(lat[:, None], (5, 7)), label="Latitude", cmap="gray", opacity=1.0, ax=ax, params=FEW
    )
    mesh = ax.collections[before]
    s, w = pacific._ground(FEW)
    at_lat, _ = pacific.places(0.5 * (s[1:] + s[:-1]), 0.5 * (w[1:] + w[:-1])[:, None])
    grey = np.asarray(mesh.get_array())[..., 0]
    low, high = at_lat.min(), at_lat.max()
    inside = np.ptp(np.asarray(mesh.get_array()), axis=-1) < 1e-9
    assert inside.mean() > 0.9
    assert np.allclose(grey[inside], ((at_lat - low) / (high - low))[inside], atol=0.02)
    with pytest.raises(InputError, match="shape"):
        plots3d.plot_map(pacific, lat, lon, np.zeros((7, 5)), label="x", ax=ax)


def test_a_whole_figure_can_be_saved(tmp_path):
    medium = PerturbedMedium(LAYER, [TravellingWave(0.1, 400.0, 1800.0, 35.0, -100.0, azimuth_deg=90.0)])
    with plots.style("column"):
        ax = plots3d.plot_globe(view(lat_deg=85.0, turn_deg=160.0), medium, quantity="density", wall="back", params=FEW)
        plots3d.plot_surface(view(lat_deg=85.0, turn_deg=160.0), medium, 6e6, ax=ax, params=FEW)
        ax.figure.savefig(tmp_path / "globe.png")
    assert (tmp_path / "globe.png").stat().st_size > 5000
    own = plt.subplots(layout="constrained")[1]
    assert plots3d.plot_globe(VIEW, ax=own, params=FEW) is own


def test_the_scene_for_a_browser(tmp_path):
    pytest.importorskip("plotly")
    path = ray(np.linspace(0.0, 1000.0, 400), 30.0, np.concatenate([np.linspace(0, 300, 200), np.linspace(300, 0, 200)]))
    figure = plots3d.interactive_globe(
        VIEW, LAYER, rays=path, surface_hz=7e6, wall="back", lines=[("link", [35.0, 40.0], [-100.0, -80.0])], params=FEW
    )
    named = {t.name: t for t in figure.data if t.name}
    assert set(named) == {"ionosphere above the path", "plasma frequency 7 MHz", "link", "landed (1)", "transmitter"}
    # every point of the ray is at its height above a sphere, heights scaled, and 30 km to the right (y is to the left)
    line = named["landed (1)"]
    x, y, z = (np.asarray(v, dtype=float)[:-1] for v in (line.x, line.y, line.z))
    radius = np.sqrt(x**2 + y**2 + (z + RE_KM) ** 2)
    along, height, right, _ = np.asarray(line.customdata, dtype=float)[:-1].T
    assert np.allclose(radius, RE_KM + 2.0 * height, atol=0.01) and np.allclose(right, 30.0, atol=0.01)
    assert np.allclose(y, -radius * np.sin(30.0 / RE_KM), atol=0.01) and along[-1] == pytest.approx(1000.0, abs=0.01)
    figure.write_html(tmp_path / "scene.html", include_plotlyjs="cdn")
    assert (tmp_path / "scene.html").stat().st_size < 2_000_000


def test_the_flat_figures_do_not_load_this_part():
    code = "import sys, skymamba.plots; print([m for m in sys.modules if 'plots3d' in m or m in ('plotly', 'matplotlib.pyplot')])"
    code += "; import skymamba; skymamba.plots3d; print('plotly' in sys.modules, 'matplotlib.pyplot' in sys.modules)"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split("\n")[:2] == ["[]", "False False"]
