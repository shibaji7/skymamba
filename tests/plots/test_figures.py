# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Profiles, maps, ionograms, fields, and what all figures share."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from matplotlib import colors
from matplotlib import pyplot as plt

from skymamba import optional, plots
from skymamba.absorption import AbsorptionMap
from skymamba.contracts import Mode, RayPath, RayStatus
from skymamba.errors import InputError, MissingDependencyError, MissingInputError
from skymamba.ionosphere.analytic import ChapmanLayer, ParabolicLayer, UniformMedium
from skymamba.plots import _style
from skymamba.plots.ground import latitude_text, longitude_text
from skymamba.units import density_from_plasma_frequency_m3, plasma_frequency_hz

ALT = np.linspace(60.0, 600.0, 541)
MEDIUM = ChapmanLayer(peak_ne_m3=1.0e12, nu_hz=1.0e3, b_enu_t=(0.0, 2.0e-5, -4.0e-5), top_km=500.0)


def a_ray(lat, lon, status=RayStatus.GROUND, mode=Mode.O, start=(0.0, 175.0)):
    two = np.zeros(2)
    lats, lons = np.array([start[0], lat]), np.array([start[1], lon])
    return RayPath(1e7, mode, status, lats, lons, two, np.zeros((2, 3)), two, two, two)


# --- profiles


def test_density_profile_is_the_profile_with_gaps_outside():
    ax = plots.plot_density_profile(MEDIUM, 0, 0, ALT)
    x, y = ax.lines[0].get_data()
    inside = ALT <= 500.0
    assert np.allclose(x[inside], MEDIUM.profile(ALT)[0][inside]) and np.isnan(x[~inside]).all() and np.array_equal(y, ALT)
    assert ax.get_xlabel() == "Electron density (m$^{-3}$)" and ax.get_ylabel() == "Height (km)" and ax.get_xscale() == "log"
    assert ax.get_xlim() == pytest.approx((1e6, 2e12))  # not down to the 1e-60 of the lowest heights
    ax = plots.plot_density_profile(ParabolicLayer(peak_ne_m3=1e12), 0, 0, ALT, quantity="plasma_frequency")
    assert np.nanmax(ax.lines[0].get_xdata()) == pytest.approx(float(plasma_frequency_hz(1e12)) / 1e6)
    assert np.isnan(ax.lines[0].get_xdata()[0]) and "MHz" in ax.get_xlabel()


def test_two_media_share_the_axes():
    ax = plots.plot_density_profile(MEDIUM, 0, 0, ALT, label="day")
    plots.plot_density_profile(replace(MEDIUM, peak_ne_m3=1e11), 0, 0, ALT, label="night", color=_style.VERMILION, ax=ax)
    assert ax.get_xlim() == pytest.approx((1e6, 2e12)) and len(ax.lines) == 2
    plots.plot_density_profile(UniformMedium(), 0, 0, ALT).figure.canvas.draw()  # nothing to draw, and no warning


def test_index_of_both_modes_along_and_across_the_field():
    """Without collisions n^2 = 1 - X for O across the field, 1 - X/(1 -+ Y) along it."""
    f, y = 5.0e6, 0.2
    b = y * f * 2.0 * np.pi * 9.1093837e-31 / 1.602176634e-19
    m = UniformMedium(ne_m3=float(density_from_plasma_frequency_m3(0.5 * f)), b_enu_t=(0.0, b, 0.0))
    ax = plots.plot_index_profile(m, 0, 0, ALT, f)  # straight up, across the field
    assert ax.lines[0].get_xdata()[0] == pytest.approx(np.sqrt(0.75), rel=1e-6)
    ax = plots.plot_index_profile(m, 0, 0, ALT, f, elevation_deg=0.0, azimuth_deg=0.0)  # north, along it
    want = [np.sqrt(1.0 - 0.25 / (1.0 + s * y)) for s in (1, -1)]
    assert [line.get_xdata()[0] for line in ax.lines] == pytest.approx(want, rel=1e-6)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["O mode", "X mode"]
    assert "5 MHz" in ax.get_xlabel() and ax.lines[0].get_linestyle() != ax.lines[1].get_linestyle()


def test_index_axis_is_limited_at_a_resonance():
    ax = plots.plot_index_profile(replace(MEDIUM, nu_hz=None), 0, 0, ALT, 7e6)
    assert ax.get_xlim()[0] == 0.0 and 1.0 < ax.get_xlim()[1] <= 2.0


def test_profiles_say_what_is_missing():
    bare = ChapmanLayer()
    with pytest.raises(MissingInputError, match="nu_hz"):
        plots.plot_collision_profile(bare, 0, 0, ALT)
    with pytest.raises(MissingInputError, match="ISOTROPIC"):
        plots.plot_index_profile(bare, 0, 0, ALT, 5e6)
    assert plots.plot_index_profile(bare, 0, 0, ALT, 5e6, modes=[Mode.ISOTROPIC]).get_legend() is None
    with pytest.raises(InputError, match="modes"):
        plots.plot_index_profile(bare, 0, 0, ALT, 5e6, modes=[])
    with pytest.raises(InputError, match="increasing"):
        plots.plot_density_profile(bare, 0, 0, ALT[::-1])


def test_three_panels():
    made = plots.plot_profiles(MEDIUM, 0, 0, ALT, 5e6)
    assert [a.get_xlabel().split(" (")[0] for a in made] == [
        "Electron density",
        "Collision frequency",
        "Refractive index at 5 MHz",
    ]
    assert "s$^{-1}$" in made[1].get_xlabel() and np.nanmax(made[1].lines[0].get_xdata()) == 1e3
    own = plt.subplots(1, 3)[1]
    assert plots.plot_profiles(MEDIUM, 0, 0, ALT, 5e6, axes=own) == list(own)
    with pytest.raises(InputError, match="three"):
        plots.plot_profiles(MEDIUM, 0, 0, ALT, 5e6, axes=own[:2])


# --- ground


def test_degrees_as_text():
    assert [longitude_text(v) for v in (0, 285, -75, 180, -180, 190.5)] == ["0°", "75°W", "75°W", "180°", "180°", "169.5°W"]
    assert [latitude_text(v) for v in (0, 12, -12.5)] == ["0°", "12°N", "12.5°S"]


def test_landings_across_the_date_line_stay_together():
    rays = [a_ray(5, 179.0), a_ray(6, -179.0), a_ray(7, -178, mode=Mode.X), a_ray(8, 0, RayStatus.PENETRATED)]
    ax = plots.plot_landings(rays)
    drawn = np.concatenate([c.get_offsets() for c in ax.collections])
    assert sorted(map(tuple, drawn.tolist())) == [(175.0, 0.0), (179.0, 5.0), (181.0, 6.0), (182.0, 7.0)]
    box = ax.get_legend()
    assert box.get_title().get_text() == "3 of 4 rays landed"
    assert [t.get_text() for t in box.get_texts()] == ["O mode (2)", "X mode (1)", "transmitter"]
    assert "degrees" in ax.get_xlabel() and "degrees" in ax.get_ylabel()


def test_landing_values_belong_to_their_rays():
    rays = [a_ray(1, 1), a_ray(2, 2, RayStatus.LEFT_GRID), a_ray(3, 3), a_ray(4, 4)]
    ax = plots.plot_landings(rays, values=[10.0, 20.0, 30.0, np.nan], label="Loss (dB)")
    assert ax.collections[0].get_array().tolist() == [10.0, 30.0] and ax.figure.axes[1].get_xlabel() == "Loss (dB)"
    assert "no value (1)" in [t.get_text() for t in ax.get_legend().get_texts()]
    plots.plot_landings(rays[1:2], values=[1.0], label="Loss (dB)").figure.canvas.draw()  # none landed
    for bad in ({"values": [1.0], "label": "x"}, {"values": [1.0] * 4}):
        with pytest.raises(InputError, match="label"):
            plots.plot_landings(rays, **bad)
    with pytest.raises(InputError, match="no rays"):
        plots.plot_landings([])


def test_map_cells_are_centred_and_rays_fall_on_them():
    lat, lon = np.arange(-10.0, 11.0, 5.0), np.array([170.0, 175.0, 180.0, -175.0, -170.0])
    v = np.arange(25.0).reshape(5, 5)
    v[0, 0] = np.nan
    ax = plots.plot_map(lat, lon, v, label="Loss (dB)")
    mesh = ax.collections[0]
    assert ax.get_xlim() == (167.5, 192.5) and ax.get_ylim() == (-12.5, 12.5)
    assert mesh.get_array().mask.sum() == 1 and mesh.get_array()[1, 2] == 7.0
    assert ax.get_legend().get_texts()[0].get_text() == "no value" and ax.figure.axes[1].get_xlabel() == "Loss (dB)"
    assert plots.plot_landings([a_ray(5, -172.0, start=(0.0, -179.0))], ax=ax) is ax
    assert ax.collections[-2].get_offsets().tolist() == [[188.0, 5.0]] and ax.get_xlim() == (167.5, 192.5)
    with pytest.raises(InputError, match="latitudes, longitudes"):
        plots.plot_map(lat, lon[:4], v.T[:5], label="x")


def test_absorption_map_draws_the_frequency_asked_for():
    lat, lon, f = np.array([0.0, 5.0]), np.array([0.0, 5.0, 10.0]), np.array([5e6, 1e7])
    db = np.arange(12.0).reshape(2, 2, 3)
    result = AbsorptionMap(f, lat, lon, db, db, db, db, Mode.X, two_way=True)
    ax = plots.plot_absorption_map(result, 1e7)
    assert np.array_equal(ax.collections[0].get_array(), db[1])
    assert ax.figure.axes[1].get_xlabel() == "Vertical absorption at 10 MHz, X mode, two ways (dB)"
    for wrong in (None, 6e6):
        with pytest.raises(InputError, match="freq_hz"):
            plots.plot_absorption_map(result, wrong)
    one = AbsorptionMap(f[:1], lat, lon, db[:1], db[:1], db[:1], db[:1], Mode.ISOTROPIC, two_way=False)
    assert "5 MHz, no magnetic field, one way" in plots.plot_absorption_map(one).figure.axes[1].get_xlabel()


# --- ionogram


def test_missing_echoes_stay_gaps_and_single_ones_are_seen():
    f = np.linspace(2e6, 6e6, 41)
    o = np.linspace(200.0, 400.0, 41)
    o[10:15] = np.nan
    o[[20, 22]] = np.nan
    ax = plots.plot_ionogram(f, {Mode.O: o, Mode.X: np.full(41, np.nan)}, max_height_km=500.0)
    line = ax.lines[0]
    assert np.array_equal(line.get_ydata(), o, equal_nan=True) and np.allclose(line.get_xdata(), f / 1e6)
    marked = line.get_markevery()
    assert 21 in marked and not np.isnan(o[marked]).any() and len(marked) < 20
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["O mode", "X mode: no echo"]
    assert ax.get_xlabel() == "Frequency (MHz)" and ax.get_ylabel() == "Virtual height (km)" and ax.get_ylim() == (0.0, 500.0)
    assert ax.lines[0].get_marker() != ax.lines[1].get_marker()


def test_ionogram_refuses_what_does_not_fit():
    with pytest.raises(InputError, match="no traces"):
        plots.plot_ionogram([1e6, 2e6], {})
    with pytest.raises(InputError, match="shape"):
        plots.plot_ionogram([1e6, 2e6], {Mode.O: [100.0]})
    assert plots.plot_ionogram([5e6], {Mode.O: [250.0]}).lines[0].get_markevery() == [0]


# --- fields


@pytest.mark.parametrize(
    ("part", "unit", "want", "label"),
    [
        ("amplitude", "V/m", 5.0, "Amplitude (V/m)"),
        ("amplitude", None, 5.0, "Amplitude relative to the incident wave"),
        ("intensity", "V/m", 25.0, "Squared amplitude ((V/m)$^2$)"),
        ("intensity_db", None, 20.0 * np.log10(5.0), "Intensity relative to the incident wave (dB)"),
        ("intensity_db", "V/m", -6.0206, "Intensity relative to the largest (dB)"),
        ("real", "V/m", 3.0, "Field, real part (V/m)"),
    ],
)
def test_parts_of_a_field(part, unit, want, label):
    u = np.zeros((3, 4), dtype=complex)
    u[1, 2], u[2, 3], u[0, 0] = 3.0 - 4.0j, 10.0j, np.nan
    ax = plots.plot_field([0, 1, 2, 3], [10, 12, 14], u, part=part, unit=unit)
    image = ax.images[0]
    assert image.get_array()[1, 2] == pytest.approx(want, abs=1e-4) and image.get_array().mask.sum() == 1
    assert image.get_extent() == [-0.5, 3.5, 9.0, 15.0] and ax.figure.axes[1].get_xlabel() == label
    assert ax.get_xlabel() == "Distance (km)" and ax.get_ylabel() == "Height (km)"
    low, high = image.get_clim()
    assert {"real": low == -high, "intensity_db": high - low == 40.0}.get(part, low == 0.0)


def test_uneven_grids_and_refusals():
    x, z = np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0])
    assert plots.plot_field(x, z, np.ones((2, 3)), length_unit="m").get_xlabel() == "Distance (m)"
    ax = plots.plot_field(x, z, np.ones((2, 3)))
    assert ax.collections[0].get_coordinates()[0, :, 0].tolist() == [-0.5, 0.5, 2.0, 4.0]
    for part in plots.field.PARTS:
        plots.plot_field(x, z, np.zeros((2, 3)), part=part).figure.canvas.draw()
    with pytest.raises(InputError, match="heights, distances"):
        plots.plot_field(x, z, np.ones((3, 2)))
    with pytest.raises(InputError, match="part"):
        plots.plot_field(x, z, np.ones((2, 3)), part="phase")


def test_lines_along_the_ground():
    x, i = np.linspace(0.0, 10.0, 11), np.ones(11)
    i[4] = np.nan
    ax = plots.plot_along_ground(x, {"screen": i, "full wave": 0.5 * i})
    assert np.isnan(ax.lines[1].get_ydata()[4]) and ax.lines[1].get_linestyle() != ax.lines[2].get_linestyle()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["undisturbed (1)", "screen", "full wave"]
    s4 = plots.plot_along_ground(x, 0.3 * i, kind="s4")
    assert s4.get_legend() is None and "S$_4$ (no unit)" in s4.get_ylabel() and "(km)" in s4.get_xlabel()
    assert len(plots.plot_along_ground(x, i, label="Intensity (W/m$^2$)").lines) == 1
    for bad in ({}, dict.fromkeys("abcd", i), {"a": i[1:]}):
        with pytest.raises(InputError):
            plots.plot_along_ground(x, bad)


# --- what all figures share


def test_import_needs_no_matplotlib_and_the_error_names_the_extra(monkeypatch):
    code = "import sys, skymamba.plots; print('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"
    found = optional.importlib.util.find_spec
    monkeypatch.setattr(optional.importlib.util, "find_spec", lambda name: None if name == "matplotlib" else found(name))
    monkeypatch.delenv(optional.AUTO_INSTALL, raising=False)
    plane = plots.SectionPlane(0, 0, 0, 1000, 500)
    for draw in (
        lambda: plots.plot_section(plane, MEDIUM),
        lambda: plots.plot_rays(plane, a_ray(1, 1)),
        lambda: plots.plot_density_profile(MEDIUM, 0, 0, ALT),
        lambda: plots.plot_ionogram([1e6], {Mode.O: [1.0]}),
        lambda: plots.plot_landings([a_ray(1, 1)]),
        lambda: plots.plot_field([0, 1], [0, 1], np.ones((2, 2))),
        plots.style,
    ):
        with pytest.raises(MissingDependencyError, match=r"skymamba\[plots\]"):
            draw()


def test_style_ends_with_its_block():
    before = dict(plt.rcParams)
    with plots.style("column"):
        assert plt.rcParams["figure.figsize"] == [3.5, 2.7]
        assert plots.plot_ionogram([1e6, 2e6], {Mode.O: [1.0, 2.0]}).figure.get_figwidth() == 3.5
    assert dict(plt.rcParams) == before
    with pytest.raises(InputError, match="column"):
        plots.style("poster")


def test_scales_have_even_steps_of_lightness():
    """CIE lightness, computed here from the luminance: monotonic, and with no step more than twice the mean."""
    for scale in (_style.sequential(), _style.ray_ramp()):
        rgb = scale(np.linspace(0.0, 1.0, 256))[:, :3]
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        light = 116.0 * np.cbrt(linear @ [0.2126, 0.7152, 0.0722]) - 16.0
        steps = -np.diff(light)
        assert light[0] - light[-1] > 55.0 and steps.min() > 0.0 and steps.max() < 2.0 * steps.mean()
    assert colors.to_hex(_style.sequential()(0.0)) == "#f1f6fd" and colors.to_hex(_style.diverging()(1.0)) == "#b35806"
