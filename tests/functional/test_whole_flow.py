# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""What a user does in a script, from a parameter file to a figure, with an answer that is known in closed form at every stage."""

import numpy as np
import pytest
from scipy import constants as si

from skymamba import plots
from skymamba.absorption import absorption_along_ray
from skymamba.parameters import default_parameters, load_parameters
from skymamba.physics.collision import electron_neutral_species_hz
from skymamba.raytrace.ray2d import trace_plane
from skymamba.tools.geo import distance_km

from ..sounding.cases import QuasiParabolic
from ..sounding.quasi_parabolic import RE_KM, hop

FREQ_HZ = 14e6
MY_FILE = """
[collision]
nu_en_n2_a = { value = 4.66e-17, source = "twice the shipped value, to see it in the result" }

[ray2d]
max_step_km = 2.0
"""


def phase_path_km(freq_hz, elevation_deg, critical_hz, peak_km, half_km):
    """Phase path of a hop under a quasi-parabolic layer, by the integrals of `tests.sounding.quasi_parabolic`.

    With r^2 n^2 = Q + a^2 and Q = A r^2 + B r + C the phase path, the integral of r n^2/sqrt(Q) dr, is
    A int r/sqrt(Q) dr + B int 1/sqrt(Q) dr + (C + a^2) int 1/(r sqrt(Q)) dr: group path, a logarithm, and the angle over a.
    """
    ground, group = hop(freq_hz, elevation_deg, critical_hz, peak_km, half_km)
    rm, rb, el = RE_KM + peak_km, RE_KM + peak_km - half_km, np.radians(elevation_deg)
    a, rho = RE_KM * np.cos(el), freq_hz / critical_hz
    q = (rb / (rho * half_km)) ** 2
    A, B, C = 1 - 1 / rho**2 + q, -2 * rm * q, q * rm**2 - a**2
    at_base = np.sqrt(rb**2 - a**2)
    below = at_base - RE_KM * np.sin(el)
    group_in, angle_in = 0.5 * group - below, 0.5 * ground / RE_KM - (np.arccos(a / rb) - el)
    log = np.log(np.sqrt(B * B - 4 * A * C) / abs(2 * np.sqrt(A) * at_base + 2 * A * rb + B)) / np.sqrt(A)
    return 2 * (below + A * group_in + B * log + (C + a**2) * angle_in / a)


def test_from_a_parameter_file_to_a_figure(tmp_path):
    pyplot = pytest.importorskip("matplotlib.pyplot")
    (tmp_path / "my_run.toml").write_text(MY_FILE)
    params = load_parameters(tmp_path / "my_run.toml")

    # medium: the collision rate of 1e17 molecules of nitrogen per m^3 at 300 K, at every height
    shipped, nu = (float(electron_neutral_species_hz("N2", 1e17, 300.0, params=p)) for p in (default_parameters(), params))
    assert nu == pytest.approx(2 * shipped)
    medium = QuasiParabolic(nu_hz=nu, top_km=500.0)

    # rays: range, group path and phase path in closed form
    elevation = np.array([12.0, 20.0, 28.0, 34.0])
    rays = trace_plane(medium, FREQ_HZ, elevation, 60.0, tx_lat_deg=40.0, tx_lon_deg=-80.0, params=params)
    assert max(np.diff(r.group_path_km).max() for r in rays) <= 2.0 + 1e-9  # the file was read
    exact = np.array([[*hop(FREQ_HZ, e, *medium.shape), phase_path_km(FREQ_HZ, e, *medium.shape)] for e in elevation])
    found = [[distance_km(40.0, -80.0, r.lat_deg[-1], r.lon_deg[-1]), r.group_path_km[-1], r.phase_path_km[-1]] for r in rays]
    np.testing.assert_allclose(found, exact, rtol=0, atol=1e-3)

    # absorption: proportional to group path less phase path for a constant collision rate
    losses = [absorption_along_ray(medium, r, params=params) for r in rays]
    z = nu / (2 * np.pi * FREQ_HZ)
    decibels = 20 / np.log(10) * nu / (2 * si.c / 1e3 * (1 + z**2)) * (exact[:, 1] - exact[:, 2])
    np.testing.assert_allclose([loss.total_db for loss in losses], decibels, rtol=1e-5)

    # figure: the colours along the rays end at the largest loss
    plane = plots.SectionPlane(lat_deg=40.0, lon_deg=-80.0, azimuth_deg=60.0, range_km=1700.0, top_km=400.0)
    with plots.style("page"):
        along = [loss.cumulative_db for loss in losses]
        ax = plots.plot_section(plane, medium, rays=rays, color_by=along, color_label="Absorption (dB)", params=params)
        ax.figure.savefig(tmp_path / "section.png")
    (bar,) = (a for a in ax.figure.axes if a.get_xlabel() == "Absorption (dB)")
    pyplot.close("all")
    assert bar.get_xlim()[1] == pytest.approx(decibels.max(), rel=1e-5)
    assert np.ptp(pyplot.imread(tmp_path / "section.png")[..., :3]) > 0.5
