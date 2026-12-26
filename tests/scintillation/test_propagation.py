# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Runs through a medium: geometry, power, weak theory over an ensemble, convergence, edges of the window, drift."""

import dataclasses

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.errors import AccuracyWarning, GridError, InputError, ValidityWarning
from skymamba.ionosphere.analytic import ChapmanLayer, PerturbedMedium, UniformMedium
from skymamba.ionosphere.structures.bubble import PlasmaBubble
from skymamba.ionosphere.structures.irregularity import IrregularityField, PowerLawSpectrum
from skymamba.parameters import load_parameters
from skymamba.scintillation.drift import trace_speed_m_s
from skymamba.scintillation.plane import DensityCut, VerticalPlane
from skymamba.scintillation.propagation import ensemble_s4, propagate_cut
from skymamba.scintillation.weak import PhaseSpectrum, weak_scatter_s4

RE = 6371.0
C_KM_S = 299792.458
R_E = 2.8179403205e-15
F = 1.0e8
NE = 2.0e11
SPECTRUM = PowerLawSpectrum(outer_km=10.0, inner_km=0.8, index=2.25)
PLANE = VerticalPlane(0.0, 0.0, 90.0, width_km=80.0, bottom_km=300.0, top_km=360.0, dx_km=0.2, dz_km=0.4)


def medium(seed, rms=0.02, **values):
    """Irregularities at all heights of a uniform density; the plane cuts out 300 to 360 km."""
    field = IrregularityField(seed, 0.0, rms=rms, spectrum=SPECTRUM, reference_km=330.0, **values)
    return PerturbedMedium(UniformMedium(ne_m3=NE), [field])


def intensity(ground):
    return np.abs(ground.field_v_m) ** 2


class Recorder:
    """A medium that keeps where it was asked; the density is the height."""

    def __init__(self):
        self.asked = []

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        self.asked.append((lat_deg, lon_deg, alt_km, time_s))
        return (
            UniformMedium(ne_m3=1.0)
            .state(lat_deg, lon_deg, alt_km)
            .__class__(
                ne_m3=np.broadcast_arrays(lat_deg, lon_deg, alt_km)[2].copy(),
                grad_ne_m3_km=np.zeros((*np.shape(alt_km), 3)),
                dne_dt_m3_s=np.zeros(np.shape(alt_km)),
            )
        )


def test_places_of_the_plane():
    """On the equator to the east, and from a pole down a meridian: angle atan(x/(Re + z)), radius sqrt((Re + z)^2 + x^2)."""
    record = Recorder()
    plane = VerticalPlane(0.0, 20.0, 90.0, 400.0, 200.0, 600.0, 1.0, 10.0)
    cut = plane.sample(record, 7.0)
    assert cut.ne_m3.shape == (41, 400)
    assert cut.x_km.mean() == pytest.approx(0.0, abs=1e-10)
    assert (cut.inner_km, cut.outer_km) == (None, None)
    lat, lon, alt, time = record.asked[0]
    up = RE + cut.z_km[:, None]
    assert time == 7.0
    assert np.allclose(lat, 0.0, atol=1e-12)
    assert np.allclose(lon, 20 + np.degrees(np.arctan2(cut.x_km, up)))
    assert np.allclose(cut.ne_m3, np.sqrt(up**2 + cut.x_km**2) - RE)
    assert np.allclose(alt, cut.ne_m3)
    dataclasses.replace(plane, lat_deg=90.0, lon_deg=0.0, azimuth_deg=180.0).sample(record)
    assert np.allclose(record.asked[1][0], 90 - np.degrees(np.abs(np.arctan2(cut.x_km, up))))


def test_large_planes_are_sampled_in_parts():
    record = Recorder()
    cut = VerticalPlane(0.0, 0.0, 0.0, 400.0, 200.0, 600.0, 0.1, 2.0).sample(record)
    assert len(record.asked) > 1
    assert np.allclose(cut.ne_m3[:, 2000], cut.z_km, atol=1e-3)


def test_scales_are_read_from_the_structures():
    fine = IrregularityField(1, 0.0, spectrum=PowerLawSpectrum(outer_km=5.0, inner_km=0.4))
    both = PerturbedMedium(medium(1), [PlasmaBubble(0.0), fine])
    cut = dataclasses.replace(PLANE, dx_km=1.0, dz_km=10.0).sample(both)
    assert (cut.inner_km, cut.outer_km) == (0.4, 10.0)


def test_level_ionosphere_does_not_scintillate():
    """The density varies only with height. The curvature of the Earth leaves a weak lens."""
    for m in (UniformMedium(), UniformMedium(ne_m3=NE), ChapmanLayer(peak_ne_m3=1e12, peak_km=330.0)):
        ground = propagate_cut(PLANE.sample(m), F)
        assert ground.s4 < 1e-6
        assert intensity(ground).mean() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("method", ["multiple", "thin"])
def test_power_is_conserved(method):
    """The mean over the whole window stays 1 to rounding, with strong scintillation too."""
    ground = propagate_cut(PLANE.sample(medium(1, rms=0.02)), 30e6, method=method)
    assert ground.s4 > 0.3
    assert intensity(ground).mean() == pytest.approx(1.0, abs=1e-12)


def ripple(low, high, period=2.0, depth=1e9):
    """Density NE with a sinusoid between two heights, in a cut from 300 to 360 km."""
    plane = dataclasses.replace(PLANE, dz_km=0.5)
    x, z = plane.x_km, plane.z_km
    inside = ((z > low) & (z < high))[:, None]
    return DensityCut(x, z, NE + depth * inside * np.cos(2 * np.pi * x / period)), int(inside.sum()) * 0.5


@pytest.mark.parametrize(
    ("receiver", "low", "high"), [(0.0, 340.0, 352.0), (0.0, 302.0, 314.0), (700.0, 340.0, 352.0), (600.0, 302.0, 314.0)]
)
@pytest.mark.parametrize("method", ["multiple", "thin"])
def test_weak_sinusoid_from_above_and_from_below(receiver, low, high, method):
    """Phase r_e lambda N cos(q x) in each slab gives an intensity of 2 sin(q^2 d/2k) times it, S4 = sqrt(2) times the sum of phase x sin.

    Left out: the square of the phase (0.034 rad, so 1e-3 of S4), X/2 = 8e-4, and for the thin screen the spread of the distances. The
    sinusoid is fitted where the sides do not reach; there its period fits, but the usable part is not a whole number of periods, so S4
    is taken from the fit.
    """
    cut, thickness = ripple(low, high)
    ground = propagate_cut(cut, F, receiver_km=receiver, method=method)
    x, inside = ground.x_km[ground.usable], intensity(ground)[ground.usable]
    q = 2 * np.pi / 2.0
    basis = np.stack([np.ones(x.size), np.cos(q * x), np.sin(q * x)], axis=1)
    _, along, across = np.linalg.lstsq(basis, inside, rcond=None)[0]
    distances = np.abs(np.linspace(low, high, 400) - receiver) if method == "multiple" else np.abs(0.5 * (low + high) - receiver)
    turn = q**2 * distances * C_KM_S / (4 * np.pi * F)
    phase = R_E * C_KM_S * 1e3 / F * 1e9 * thickness * 1e3
    # more electrons advance the phase: exp(+i phi), and the wave exp(-i kz z) of the ripple gains +turn, so I = 1 - 2 phi sin(turn)
    assert along == pytest.approx(-2 * phase * np.mean(np.sin(turn)), abs=0.004 * 2 * phase)
    assert abs(across) < 0.004 * 2 * phase
    assert ground.distance_km == pytest.approx(abs(0.5 * (low + high) - receiver), abs=0.3)


def theory(f, thickness_km):
    return weak_scatter_s4(PhaseSpectrum.of_layer(SPECTRUM, 0.02 * NE, 60.0, f), f, 330.0, thickness_km=thickness_km)


def test_ensemble_agrees_with_weak_theory():
    """30 seeds, S4 = 0.12. The error of the theory is of the order S4^2, 1 %, and the standard error is 2 %."""
    e = ensemble_s4(medium, PLANE, F, range(30))
    assert e.s4.shape == (30, 1)
    assert e.rms_standard_error[0] < 0.03 * e.rms[0]
    assert abs(e.rms[0] - theory(F, 60.0)) < 3.5 * e.rms_standard_error[0]
    assert e.mean[0] < e.rms[0]


@pytest.mark.slow
def test_large_ensemble_agrees_with_weak_theory():
    """300 seeds at two frequencies: 0.5 % of S4, so that an error of 2 % in a factor would be seen."""
    plane = dataclasses.replace(PLANE, dx_km=0.16)
    for method, thickness in (("multiple", 60.0), ("thin", 0.0)):
        e = ensemble_s4(medium, plane, [F, 2 * F], range(1000, 1300), method=method)
        expected = np.array([theory(f, thickness) for f in (F, 2 * F)])
        assert (e.rms_standard_error < 0.006 * e.rms).all()
        assert (np.abs(e.rms - expected) < 3.5 * e.rms_standard_error).all()


def test_ensemble_statistics():
    """Mean and standard error against their definitions; the standard error of the rms is that of the squares over 2 rms."""
    plane = dataclasses.replace(PLANE, bottom_km=325.0, top_km=335.0)
    e = ensemble_s4(medium, plane, [F, 1.5 * F], (3, 1, 8), method="thin")
    singly = [[propagate_cut(plane.sample(medium(s)), f, method="thin").s4 for f in (F, 1.5 * F)] for s in (3, 1, 8)]
    assert np.allclose(e.s4, singly)
    assert np.allclose(e.mean, np.mean(singly, axis=0))
    assert np.allclose(e.standard_error, np.std(singly, axis=0, ddof=1) / np.sqrt(3))
    assert np.allclose(e.rms**2, np.mean(np.square(singly), axis=0))
    assert np.allclose(e.rms_standard_error * 2 * e.rms, np.std(np.square(singly), axis=0, ddof=1) / np.sqrt(3))


def test_convergence_with_the_spacing_of_the_heights():
    """Half of the inner scale, the largest spacing without a warning, is within 1 % of the mean intensity (S4 is 0.29)."""
    m = medium(1, rms=0.05)
    fine, *coarse = (intensity(propagate_cut(dataclasses.replace(PLANE, dz_km=dz).sample(m), F)) for dz in (0.1, 0.2, 0.4))
    off = [np.abs(c - fine).max() for c in coarse]
    assert off[0] < 0.002
    assert off[1] < 0.01


def test_convergence_with_the_horizontal_spacing():
    """A quarter of the inner scale, the largest spacing without a warning, against a third of that; the points at the same places.

    Waves beyond k = pi/dx are folded back and turn by the wrong angle. Their intensity, 4 times the phase spectrum beyond k, is wrong in
    one run and missing in the other: the mean square difference is 8 times that integral. One seed has some 100 waves there: 10 %.
    """
    m = medium(1, rms=0.05)
    coarse, fine = (propagate_cut(dataclasses.replace(PLANE, dx_km=dx).sample(m), F) for dx in (0.2, 0.2 / 3))
    assert np.allclose(fine.x_km[1::3], coarse.x_km)
    beyond = quad(PhaseSpectrum.of_layer(SPECTRUM, 0.05 * NE, 60.0, F).power, np.pi / 0.2, 60.0)[0]
    difference = (intensity(fine)[1::3] - intensity(coarse))[coarse.usable]
    assert difference.std() == pytest.approx(np.sqrt(8 * beyond), rel=0.25)
    assert difference.std() < 0.005
    assert fine.s4 == pytest.approx(coarse.s4, rel=1e-3)


def test_sides_do_not_reach_the_usable_part():
    """A window twice as wide has its sides elsewhere: the usable part of the narrow one stays the same."""
    m = medium(1, rms=0.05)
    narrow, wide = (propagate_cut(dataclasses.replace(PLANE, width_km=w).sample(m), F) for w in (100.0, 200.0))
    same = intensity(wide)[250:750]
    assert np.allclose(wide.x_km[250:750], narrow.x_km)
    difference = np.abs(same - intensity(narrow))
    assert difference[narrow.usable].max() < 3e-4
    assert difference.max() > 0.1


def test_thin_screen_equals_a_thin_layer():
    plane = dataclasses.replace(PLANE, bottom_km=329.0, top_km=331.0)
    cut = plane.sample(medium(2, rms=0.3))
    thin, layer = (propagate_cut(cut, F, method=m) for m in ("thin", "multiple"))
    # left out: diffraction within 1 km on each side of 330 km
    assert np.abs(intensity(thin) - intensity(layer))[thin.usable].max() < 0.01 * thin.s4


@pytest.mark.parametrize("azimuth", [90.0, 270.0, 60.0])
def test_pattern_moves_with_the_structures(azimuth):
    """The medium 4 s or so later against the pattern moved by whole points. This checks the sign and 1/cos(angle) of the trace speed.

    The layer moves along a round Earth and turns by 1e-4 rad on the way, 60 km thick: 6 m between top and bottom, a hundredth of a radian
    of the smallest waves.
    """
    m = medium(1, rms=0.05, drift_m_s=150.0)
    speed = trace_speed_m_s(150.0, 90.0, azimuth)
    plane = dataclasses.replace(PLANE, azimuth_deg=azimuth)
    before, after = (propagate_cut(plane.sample(m, t), F) for t in (0.0, 600.0 / abs(speed)))
    moved = np.roll(intensity(before), 3 if speed > 0 else -3)
    inside = slice(after.usable.start + 3, after.usable.stop - 3)
    assert np.abs(moved - intensity(after))[inside].max() < 0.02
    assert np.abs(intensity(before) - intensity(after))[inside].max() > 0.3


def test_indices_of_the_ground_field():
    ground = propagate_cut(PLANE.sample(medium(1, rms=0.05)), F)
    t, u = ground.time_series(100.0)
    assert t[1] == pytest.approx(2.0)
    assert np.allclose(u, ground.usable_field_v_m[::-1])
    assert ground.spacing_m == pytest.approx(200.0)
    raw, filtered = (ground.sigma_phi_rad(cutoff_per_km=c) for c in (None, 0.2))
    assert 0 < filtered < raw
    # weak scatter at 330 km is widest at waves of sqrt(2) Fresnel scales = 1.4 km
    assert 0.1 < ground.decorrelation_km < 1.0


def test_bubble_with_rough_walls():
    """The walls are where the irregularities are: outside the bubble the intensity is steady."""
    bubble = PlasmaBubble(0.0, width_km=60.0, bottom_km=250.0, top_km=550.0)
    background = ChapmanLayer(peak_ne_m3=5e10, peak_km=350.0)
    walls = IrregularityField.in_bubble(bubble, 1, rms=0.3, spectrum=SPECTRUM)
    plane = VerticalPlane(0.0, 0.0, 90.0, 200.0, 320.0, 380.0, 0.2, 0.4)
    smooth, rough = (propagate_cut(plane.sample(PerturbedMedium(background, s)), F) for s in ([bubble], [bubble, walls]))
    difference = intensity(rough) - intensity(smooth)
    x = np.abs(rough.x_km)
    assert difference[np.abs(x - 30) < 8].std() > 10 * difference[(x > 50) & (x < 70)].std()
    assert rough.s4 > 1.5 * smooth.s4


def warned(cut, **values):
    return propagate_cut(cut, **({"freq_hz": F} | values))


def test_warnings_of_the_sampling():
    m = medium(1, rms=0.001)
    for change, message in (
        ({"dx_km": 0.4}, "Fresnel scale.*dx = 0.4 km is coarse for the inner"),
        ({"dz_km": 1.0}, "dz = 1 km is coarse"),
        ({"width_km": 14.0}, "short for the outer scale"),
    ):
        with pytest.warns(AccuracyWarning, match=message):
            warned(dataclasses.replace(PLANE, **change).sample(m))


def test_focusing_inside_the_layer_warns():
    cut = dataclasses.replace(PLANE, dx_km=0.025, bottom_km=250.0, top_km=400.0, width_km=60.0).sample(medium(1, rms=0.4))
    with pytest.warns(ValidityWarning, match="focus"):
        warned(cut, freq_hz=60e6)


def test_window_too_narrow():
    with pytest.raises(GridError, match="too narrow"):
        warned(dataclasses.replace(PLANE, width_km=5.0).sample(medium(1)))


CUT = DensityCut(np.arange(100) * 0.2, np.array([300.0, 301.0]), np.full((2, 100), 1e11))


@pytest.mark.parametrize(
    "call",
    [
        lambda: propagate_cut(CUT, F, method="thick"),
        lambda: propagate_cut(CUT, 0.0),
        lambda: propagate_cut(CUT, 2e6, method="thin"),
        lambda: propagate_cut(CUT, 2e6),
        lambda: propagate_cut(CUT, F, receiver_km=300.5),
        lambda: propagate_cut(CUT, F, receiver_km=-1.0),
        lambda: propagate_cut(CUT, F, params=load_parameters(overrides={"scintillation.blend_fraction": 0.5})),
        lambda: ensemble_s4(medium, PLANE, F, [1]),
        lambda: ensemble_s4(medium, PLANE, F, [1, 1]),
        lambda: ensemble_s4(medium, PLANE, [], [1, 2]),
        lambda: DensityCut(np.arange(3.0), np.arange(2.0), np.ones((3, 2))),
        lambda: DensityCut(np.arange(3.0), np.zeros(2), np.ones((2, 3))),
        lambda: DensityCut(np.arange(3.0), np.arange(2.0), np.full((2, 3), np.nan)),
        lambda: VerticalPlane(0.0, 0.0, 90.0, 80.0, 900.0, 1100.0, 0.2, 50.0).sample(UniformMedium()),  # it ends at 1000 km
        lambda: dataclasses.replace(PLANE, lat_deg=91.0),
        lambda: dataclasses.replace(PLANE, top_km=300.0),
        lambda: dataclasses.replace(PLANE, dx_km=10.0),
    ],
)
def test_bad_input(call):
    with pytest.raises(InputError):
        call()
