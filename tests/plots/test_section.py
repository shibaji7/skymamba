# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical sections: positions against closed forms, and how rays are shown."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from skymamba import plots
from skymamba.constants import RE_KM
from skymamba.contracts import Mode, RayPath, RayStatus
from skymamba.errors import InputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, PerturbedMedium, UniformMedium
from skymamba.ionosphere.structures.sporadic_e import SporadicELayer
from skymamba.parameters import load_parameters
from skymamba.plots import _style
from skymamba.plots.section import _sample
from skymamba.tools import geo
from skymamba.units import plasma_frequency_hz

PLANE = plots.SectionPlane(35.0, -100.0, 60.0, 2000.0, 600.0)
FLAT = plots.SectionPlane(35.0, -100.0, 60.0, 2000.0, 600.0, curved=False)
LAYER = ChapmanLayer(peak_ne_m3=1.0e12, top_km=700.0)
FEW = load_parameters(overrides={"section_plot.range_cells": 20, "section_plot.height_cells": 30})


def ray(range_km, alt_km, status=RayStatus.GROUND, azimuth=60.0, mode=Mode.O):
    s, h = np.asarray(range_km, float), np.asarray(alt_km, float)
    lat, lon = geo.destination(35.0, -100.0, azimuth, s)
    up = np.tile([0.0, 0.0, 1.0], (s.size, 1))
    return RayPath(10e6, mode, status, lat, lon, h, up, s, 1.1 * s, 0.9 * s)


def vacuum(elevation_deg, length_km, n=50):
    """Range and height of a straight line from the ground, from the triangle with the centre of the Earth."""
    d, e = np.linspace(0.0, length_km, n), np.radians(elevation_deg)
    r = np.sqrt(RE_KM**2 + d**2 + 2.0 * RE_KM * d * np.sin(e))
    return RE_KM * np.arctan2(d * np.cos(e), RE_KM + d * np.sin(e)), r - RE_KM


def legend(ax):
    box = ax.get_legend()
    return box.get_title().get_text(), [t.get_text() for t in box.get_texts()]


def ends(ax):
    """Markers at the ends of rays: (x, y, is it filled)."""
    lines = [m for m in ax.lines if m.get_linestyle() == "None" and len(m.get_xdata()) and m.get_marker() not in ("None", "")]
    return [(x, y, m.get_markerfacecolor() != "white") for m in lines for x, y in zip(*m.get_data(), strict=True)]


def test_a_point_is_where_the_circle_says():
    s, h = np.array([0.0, 400.0, 1000.0, 2000.0]), np.array([0.0, 100.0, 600.0, 300.0])
    x, y = PLANE.xy(s, h)
    assert np.allclose(np.hypot(x, y + RE_KM), RE_KM + h, rtol=1e-14)  # true height
    assert np.allclose(np.arctan2(x, y + RE_KM) * RE_KM, s - 1000.0, atol=1e-9)  # true range
    assert y[2] == 600.0 and x[2] == 0.0  # the top of the middle


def test_distances_in_the_curved_drawing_are_true():
    s, h = np.array([100.0, 1700.0]), np.array([50.0, 420.0])
    lat, lon = PLANE.places(s)
    p = geo.unit_vector(lat, lon) * (RE_KM + h)[:, None]
    x, y = PLANE.xy(s, h)
    assert np.hypot(*(np.diff(v)[0] for v in (x, y))) == pytest.approx(np.linalg.norm(p[1] - p[0]), rel=1e-12)


def test_a_vacuum_ray_is_straight_in_the_curved_drawing_only():
    s, h = vacuum(10.0, 1500.0)
    x, y = PLANE.xy(s, h)
    off = (x - x[0]) * (y[-1] - y[0]) - (y - y[0]) * (x[-1] - x[0])
    assert np.abs(off).max() / 1500.0 < 1e-8  # km from the straight line
    slope = np.diff(FLAT.xy(s, h)[1]) / np.diff(FLAT.xy(s, h)[0])
    assert (np.diff(slope) > 0.0).all()  # bends upwards


def test_projection_against_the_spherical_triangle():
    lat, lon = geo.destination(35.0, -100.0, 60.0 + np.array([0.0, 7.0, -7.0, 180.0]), 1500.0)
    s, right = PLANE.project(lat, lon)
    a, c = np.radians(7.0), 1500.0 / RE_KM
    side, along = np.arcsin(np.sin(c) * np.sin(a)) * RE_KM, np.arctan(np.tan(c) * np.cos(a)) * RE_KM  # Napier's rules
    assert np.allclose(right, [0.0, side, -side, 0.0], atol=1e-6) and np.allclose(s, [1500.0, along, along, -1500.0], atol=1e-6)


@pytest.mark.parametrize("plane", [PLANE, FLAT])
def test_the_medium_is_drawn_at_its_height(plane):
    ax = plots.plot_section(plane, LAYER, params=FEW)
    mesh = ax.collections[0]
    corners, values = mesh.get_coordinates(), mesh.get_array()
    assert corners.shape == (31, 21, 2) and values.shape == (30, 20)
    assert np.allclose(corners[10, 5], plane.xy(500.0, 200.0))
    assert np.allclose(values[14], plasma_frequency_hz(LAYER.profile(np.array(290.0))[0]) / 1e6)  # the cell from 280 to 300 km
    assert values.argmax(axis=0).tolist() in ([14] * 20, [15] * 20)


def test_ground_is_curved_and_nothing_is_drawn_through_the_earth():
    ax = plots.plot_section(PLANE, rays=ray(*vacuum(5.0, 1000.0), RayStatus.MAX_LENGTH))
    ground = ax.patches[0].get_xy()
    assert np.hypot(ground[:, 0], ground[:, 1] + RE_KM).max() == pytest.approx(RE_KM)
    for line in ax.lines:
        if len(line.get_xdata()) == 50:
            assert (np.hypot(line.get_xdata(), line.get_ydata() + RE_KM) > RE_KM - 1e-6).all()
    assert ax.get_aspect() == 1.0


def test_stretch_keeps_positions_and_changes_the_aspect():
    tall = plots.SectionPlane(35.0, -100.0, 60.0, 2000.0, 600.0, vertical_stretch=3.0)
    assert np.array_equal(tall.xy(500.0, 200.0), PLANE.xy(500.0, 200.0))
    assert plots.plot_section(tall).get_aspect() == 3.0


@pytest.mark.parametrize("plane", [PLANE, FLAT])
def test_labels_have_units(plane):
    ax = plots.plot_section(plane, LAYER, quantity="density", params=FEW)
    ax.figure.canvas.draw()
    assert ax.get_xlabel() == "Ground range (km), azimuth 60°" and ax.get_ylabel() == "Height (km)"
    assert "m$^{-3}$" in ax.figure.axes[1].get_xlabel()
    if plane.curved:
        assert {"0", "500", "2000", "200", "600"} <= {t.get_text() for t in ax.texts}


def test_every_status_has_its_own_line_marker_and_name():
    marks = _style.STATUSES
    assert set(marks) == set(RayStatus)
    for part in ("label", "marker"):
        assert len({getattr(m, part) for m in marks.values()}) == len(marks)
    assert len({(m.color, str(m.line)) for m in marks.values()}) == len(marks)
    rays = [ray([0, 500, 1000], [0, 200, 100], s) for s in RayStatus]
    title, names = legend(plots.plot_rays(PLANE, [*rays, rays[0]]))
    assert title == "" and names == [f"{m.label} ({2 if s is RayStatus.GROUND else 1})" for s, m in marks.items()]


def test_markers_sit_at_the_true_end_and_are_open_where_a_ray_leaves_the_drawing():
    landed, high = ray([0, 500, 1000], [0, 200, 0]), ray([0, 100, 200], [0, 500, 700], RayStatus.PENETRATED)
    far, behind = ray([0, 1900, 2100], [0, 200, 0]), ray([0, 100, -100], [0, 100, 100])
    ax = plots.plot_rays(PLANE, [landed, high, far, behind])
    want = [(1000.0, 0.0, True), (150.0, 600.0, False), (2000.0, 100.0, False), (0.0, 100.0, False)]
    got = sorted(ends(ax))
    for (s, h, filled), (x, y, f) in zip(sorted((*map(float, PLANE.xy(s, h)), k) for s, h, k in want), got, strict=True):
        assert (x, y) == pytest.approx((s, h), abs=1e-6) and filled == f
    assert legend(ax)[1][-1] == "open: goes on outside"


def test_a_ray_that_becomes_nan_ends_at_its_last_point():
    ax = plots.plot_rays(FLAT, ray([0, 100, np.nan], [0, 100, np.nan], RayStatus.FAILED))
    assert [e == pytest.approx((100.0, 100.0, False)) for e in ends(ax)] == [True]


def test_the_figure_says_what_it_cannot_show():
    aside, elsewhere = ray([0, 500, 1000], [0, 200, 0], azimuth=50.0), ray([-500, -900], [0, 10])
    title, _ = legend(plots.plot_rays(PLANE, [aside, elsewhere]))
    far = RE_KM * np.arcsin(np.sin(1000.0 / RE_KM) * np.sin(np.radians(10.0)))
    assert f"up to {far:.3g} km to the left" in title and "1 of 2 rays are not inside" in title
    assert legend(plots.plot_rays(PLANE, ray([0, 500], [0, 200], azimuth=60.01)))[0] == ""  # 90 m
    assert legend(plots.plot_rays(PLANE, elsewhere))[0].startswith("1 of 1")


def test_color_along_the_ray():
    r = ray([0, 500, 1000, 1500], [0, 200, 100, 0], azimuth=70.0)
    ax = plots.plot_section(PLANE, LAYER, rays=r, color_by="group_path", params=FEW)
    assert np.allclose(ax.collections[-1].get_array(), [275.0, 825.0, 1375.0])  # the middle of each piece
    assert ax.figure.axes[-1].get_xlabel() == "Group path (km)"
    signed = plots.plot_rays(PLANE, r, color_by="sideways").collections[-1]
    assert signed.norm.vmin == -signed.norm.vmax and signed.get_array().min() > 0.0  # 70 degrees is right of 60
    own = plots.plot_rays(PLANE, r, color_by=[[0, 1, np.nan, 3]], color_label="Absorption (dB)", colorbar=False)
    assert own.collections[-1].get_array().mask.tolist() == [False, True, True] and len(own.figure.axes) == 1


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"color_by": "speed"}, "group_path"),
        ({"color_by": [[0, 1, 2]]}, "color_label"),
        ({"color_by": [[0, 1]], "color_label": "x (km)"}, "one value for each"),
        ({"color_by": [], "color_label": "x (km)"}, "one array for each ray"),
    ],
)
def test_bad_colors_are_refused(settings, message):
    with pytest.raises(InputError, match=message):
        plots.plot_rays(PLANE, ray([0, 500, 1000], [0, 200, 0]), **settings)
    assert not plt.get_fignums()  # no empty figure is left behind


@pytest.mark.parametrize(
    "change", [{"range_km": 0.0}, {"range_km": 21000.0}, {"top_km": -1.0}, {"lat_deg": 91.0}, {"azimuth_deg": np.nan}]
)
def test_impossible_planes_are_refused(change):
    given = {"lat_deg": 0.0, "lon_deg": 0.0, "azimuth_deg": 0.0, "range_km": 100.0, "top_km": 100.0}
    with pytest.raises(InputError):
        plots.SectionPlane(**{**given, **change})


def test_thin_layers_are_never_lost():
    thin = EpsteinLayer(peak_ne_m3=1.0e11, peak_km=106.7, scale_km=0.1)  # 0.2 km in cells of 20 km
    _, h, ne = _sample(FLAT, thin, 0.0, 0.1, FEW)
    row = int(np.searchsorted(h, 106.7)) - 1
    assert (ne[row] > 0.5e11).all() and np.delete(ne, row, axis=0).max() < 1e3
    many = load_parameters(overrides={"section_plot.range_cells": 5, "section_plot.height_cells": 600})
    seen = _sample(FLAT, thin, 0.0, 6.0, many)[2] > 0.5e11  # cells of 1 km, pixels of 6 km
    assert (seen.sum(axis=0) >= 6).all() and (seen.sum(axis=0) <= 8).all()


def test_a_patch_stays_where_it_is():
    lat, lon = FLAT.places(1000.0)
    patch = SporadicELayer(float(lat), float(lon), foEs_hz=5e6, thickness_km=1.0, length_km=300.0, width_km=300.0)
    ax = plots.plot_section(FLAT, PerturbedMedium(UniformMedium(), [patch]), params=FEW)
    columns = np.flatnonzero(ax.collections[0].get_array().max(axis=0) > 1.0)
    assert columns.min() >= 7 and columns.max() <= 12  # of 20 cells of 100 km


def test_outside_the_medium_is_grey_and_named():
    ax = plots.plot_section(plots.SectionPlane(0, 0, 0, 1000, 1000), LAYER, params=FEW)
    values = ax.collections[0].get_array()
    assert values.mask[21:].all() and not values.mask[:21].any()  # above 700 km
    assert legend(ax)[1] == ["outside the medium"]
    everywhere = plots.plot_section(FLAT, UniformMedium(ne_m3=np.nan), params=FEW)
    assert everywhere.collections[0].get_array().mask.all()


def test_empty_space_and_limits():
    for quantity in ("density", "plasma_frequency"):
        plots.plot_section(FLAT, UniformMedium(), quantity=quantity, params=FEW).figure.canvas.draw()
    ax = plots.plot_section(FLAT, LAYER, quantity="density", limits=(1e11, 5e11), colorbar=False, params=FEW)
    assert ax.collections[0].get_clim() == (1e11, 5e11) and len(ax.figure.axes) == 1
    with pytest.raises(InputError, match="density"):
        plots.plot_section(FLAT, LAYER, quantity="temperature")


def test_two_sections_in_a_figure_of_the_user():
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(6, 7), layout="constrained")
    rays = [ray([0, 500, 1000], [0, 200, 0]), ray([0, 100, 200], [0, 500, 700], RayStatus.PENETRATED)]
    assert plots.plot_section(PLANE, LAYER, rays=rays, ax=top, params=FEW) is top
    assert plots.plot_section(FLAT, LAYER, rays=rays, ax=bottom, params=FEW) is bottom
    figure.canvas.draw()  # the layout warns if there is no room
    assert min(a.get_position().width for a in (top, bottom)) > 0.6
    assert plt.get_fignums() == [figure.number]


@pytest.mark.parametrize("width", ["column", "page"])
def test_nothing_is_cut_off_in_print(width):
    rays = [ray([0, 500, 1000], [0, 200, 0], s) for s in (RayStatus.GROUND, RayStatus.PENETRATED, RayStatus.MAX_LENGTH)]
    for plane in (PLANE, FLAT):
        with plots.style(width):
            ax = plots.plot_section(plane, LAYER, rays=rays, params=FEW)
            ax.figure.canvas.draw()
            box, page = ax.figure.get_tightbbox(), ax.figure.bbox_inches
        assert box.x0 >= -0.01 and box.y0 >= -0.01 and box.x1 <= page.x1 + 0.01 and box.y1 <= page.y1 + 0.01
