# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Random irregularities."""

import numpy as np
import pytest
from scipy.integrate import quad

from skymamba.contracts import Structure
from skymamba.errors import InputError
from skymamba.ionosphere.structures.bubble import PlasmaBubble
from skymamba.ionosphere.structures.irregularity import IrregularityField, PowerLawSpectrum
from skymamba.parameters import load_parameters

from . import structures_reference as ref

SPECTRUM = PowerLawSpectrum(outer_km=10.0, inner_km=1.0, index=2.0)
R0 = ref.RE + 400.0


def plane(field, east_km, up_km):
    """Factor on the magnetic equator, at distances to the east and up from the anchor (reference geometry)."""
    east_km, up_km = np.broadcast_arrays(np.asarray(east_km, float), np.asarray(up_km, float))
    dipole = (field.equator_lat_deg, field.lon_deg, field.declination_deg)
    at = ref.field_line(
        field.reference_km + up_km.ravel(), 0.0, np.degrees(east_km.ravel() / (ref.RE + field.reference_km)), *dipole
    )
    return field.state(*at).factor.reshape(east_km.shape)


def test_gradient_and_rate_equal_differences():
    rng = np.random.default_rng(0)
    bubble = PlasmaBubble(-60.0, equator_lat_deg=5.0, declination_deg=-15.0, drift_m_s=120.0, tilt_west_deg=10.0)
    apex, m, e = rng.uniform(200, 900, 10000), rng.uniform(-15, 15, 10000), rng.uniform(-1, 1, 10000)
    lat, lon, alt = ref.field_line(apex, m, e, 5.0, -60.0, -15.0)
    for field in (
        IrregularityField(3, -60.0, 5.0, -15.0, rms=0.5, spectrum=SPECTRUM, drift_m_s=90.0),
        IrregularityField.in_bubble(bubble, 4, "walls", rms=0.5, spectrum=SPECTRUM),
        IrregularityField.in_bubble(bubble, 4, "inside", rms=0.5, spectrum=SPECTRUM),
    ):
        s = field.state(lat, lon, alt, 50.0)
        grad, rate = ref.numerical_derivatives(lambda *a, f=field: f.state(*a).factor, lat, lon, alt, 50.0, 1e-3, 0.005)
        assert np.abs(s.grad_factor_km - grad).max() < 1e-5 * np.abs(s.grad_factor_km).max()
        assert np.abs(s.dfactor_dt_s - rate).max() < 1e-5 * np.abs(s.dfactor_dt_s).max()


def test_gradient_equals_differences_where_the_field_fades_out():
    field = IrregularityField(3, 0.0, rms=0.5, spectrum=SPECTRUM)
    rng = np.random.default_rng(1)
    lat, lon, alt = ref.field_line(
        rng.uniform(2300, 3100, 5000), rng.uniform(-30, 30, 5000), rng.uniform(-1, 1, 5000), 0.0, 0.0, 0.0
    )
    s = field.state(lat, lon, alt)
    grad, _ = ref.numerical_derivatives(lambda *a: field.state(*a).factor, lat, lon, alt, 0.0, 1e-3, 1.0)
    assert (s.factor == 1.0).any() and (s.factor != 1.0).mean() > 0.5
    assert np.abs(s.grad_factor_km - grad).max() < 1e-5 * np.abs(s.grad_factor_km).max()


def test_same_factor_along_a_field_line():
    field = IrregularityField(1, -60.0, 5.0, -15.0, spectrum=SPECTRUM)
    f = field.state(*ref.field_line(450.0, np.linspace(-14, 14, 29), 0.3, 5.0, -60.0, -15.0)).factor
    np.testing.assert_allclose(f, f[14], atol=1e-8)


def assert_mean(sample, expected, relative_error):
    """The mean over seeds is within 3.5 of its own standard errors, and that error is small enough to mean something."""
    error = np.std(sample, ddof=1) / np.sqrt(len(sample))
    assert error < relative_error * expected
    assert abs(np.mean(sample) - expected) < 3.5 * error


@pytest.mark.parametrize("rms", [0.05, 0.3, 1.0])
def test_mean_and_rms_over_seeds(rms):
    x = np.arange(0.0, 80.0, 0.5)
    fields = [plane(IrregularityField(s, 0.0, rms=rms, spectrum=SPECTRUM), x[:, None], x[None, :] - 40.0) for s in range(60)]
    assert_mean([np.mean((f - 1.0) ** 2) for f in fields], rms**2, 0.06)
    assert_mean([f.mean() for f in fields], 1.0, 0.03)


def line_spectra(spectrum, seeds, direction, step):
    """Mean power spectrum of ln(factor) along straight lines of 160 km, with a Hann window (the lines cross several tiles)."""
    s = np.arange(0.0, 160.0, step)
    across = np.linspace(0.0, 150.0, 24)[:, None]
    total = np.zeros(s.size // 2 + 1)
    for seed in seeds:
        field = IrregularityField(seed, 0.0, rms=0.1, spectrum=spectrum)
        f = plane(field, s[None, :], across - 80.0) if direction == "east" else plane(field, across, s[None, :] - 80.0)
        total += np.mean(np.abs(np.fft.rfft(np.log(f) * np.hanning(s.size), axis=1)) ** 2, axis=0)
    return 2 * np.pi * np.fft.rfftfreq(s.size, step)[1:], total[1:]


@pytest.mark.parametrize("index", [5 / 3, 2.25, 3.0])
def test_slope_in_the_inertial_range(index):
    spectrum = PowerLawSpectrum(outer_km=16.0, inner_km=0.05, index=index, tile_outer_scales=3.0)
    k, power = line_spectra(spectrum, range(4), "east", 0.0125)
    use = (k > 8 * 2 * np.pi / 16.0) & (k < 2 * np.pi / 0.05 / 12)
    # from its closed form the expected spectrum is flatter than k^-index by at most 0.02 index at one end and steeper by 0.014 at the other
    slope = np.polyfit(np.log(k[use]), np.log(power[use]), 1)[0]
    assert use.sum() > 20
    assert slope == pytest.approx(-index, abs=0.1)  # one seed scatters by 0.07, four by 0.035


@pytest.mark.slow
def test_slope_has_no_bias():
    """Mean over 16 seeds against the slope of the closed form, fitted in the same band."""
    spectrum = PowerLawSpectrum(outer_km=16.0, inner_km=0.05, index=5 / 3, tile_outer_scales=3.0)
    k0, ki = 2 * np.pi / 16.0, 2 * np.pi / 0.05

    def fitted(k, power):
        use = (k > 8 * k0) & (k < ki / 12)
        return np.polyfit(np.log(k[use]), np.log(power[use]), 1)[0]

    def along_a_line(kx):
        return quad(lambda ky: (k0**2 + kx**2 + ky**2) ** (-4 / 3) * np.exp(-(kx**2 + ky**2) / ki**2), 0.0, 60 * kx, limit=400)[0]

    slopes = [fitted(*line_spectra(spectrum, [seed], "east", 0.0125)) for seed in range(16)]
    band = np.linspace(8 * k0, ki / 12, 192)[1:-1]
    error = np.std(slopes, ddof=1) / 4.0
    assert error < 0.03
    assert abs(np.mean(slopes) - fitted(band, np.array([along_a_line(v) for v in band]))) < 3.5 * error


@pytest.mark.parametrize("direction", ["east", "up"])
def test_spectrum_along_a_line_is_the_integral_of_the_plane_spectrum(direction):
    """From the outer scale to the inner scale."""
    k, power = line_spectra(SPECTRUM, range(30), direction, 0.05)
    k0, ki = 2 * np.pi / 10.0, 2 * np.pi / 1.0

    def along_a_line(kx):
        return quad(lambda ky: (k0**2 + kx**2 + ky**2) ** -1.5 * np.exp(-(kx**2 + ky**2) / ki**2), 0.0, 6 * ki, limit=300)[0]

    use = (k > 3 * 2 * np.pi / 160.0) & (k <= ki)  # the window mixes the lowest lines
    ratio = power[use] / np.array([along_a_line(v) for v in k[use]])
    bands = np.array([b.mean() for b in np.array_split(ratio, 8)])
    np.testing.assert_allclose(bands / bands.mean(), 1.0, atol=0.12)


def test_isotropic_across_the_field():
    """The mean square difference over 2 km is the same to the east, upwards and along both diagonals."""
    x = np.arange(0.0, 80.0, 1.0)[:, None]
    result = []
    for angle in np.radians([0.0, 45.0, 90.0, 135.0]):
        total = 0.0
        for seed in range(20):
            field = IrregularityField(seed, 0.0, spectrum=SPECTRUM)
            shifted = plane(field, x + 2.0 * np.cos(angle), x.T - 40.0 + 2.0 * np.sin(angle))
            total += np.mean((plane(field, x, x.T - 40.0) - shifted) ** 2)
        result.append(total)
    np.testing.assert_allclose(result / np.mean(result), 1.0, atol=0.03)


def test_seed_fixes_the_field():
    x = np.linspace(0.0, 78.0, 300)
    a = IrregularityField(11, 0.0, spectrum=SPECTRUM)
    np.testing.assert_array_equal(plane(a, x, 3.0), plane(IrregularityField(11, 0.0, spectrum=SPECTRUM), x, 3.0))
    assert abs(np.corrcoef(plane(a, x, 3.0), plane(a.reseeded(12), x, 3.0))[0, 1]) < 0.5


def test_never_negative_and_finite_everywhere():
    lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 181))
    bubble = PlasmaBubble(0.0, depth=1.0)
    for field in (IrregularityField(1, 0.0, rms=10.0, spectrum=SPECTRUM), IrregularityField.in_bubble(bubble, 1, rms=10.0)):
        s = field.state(lat, lon, 300.0)
        assert s.factor.min() >= 0.0 and np.isfinite(s.factor).all() and np.isfinite(s.grad_factor_km).all()


def test_missing_positions_give_missing_factors():
    s = IrregularityField(1, 0.0, spectrum=SPECTRUM).state([0.0, 0.0], [0.0, 0.0], [np.nan, 400.0])
    assert np.isnan(s.factor[0]) and np.isfinite(s.factor[1])


def test_only_in_the_walls_or_inside():
    bubble = PlasmaBubble(0.0, bottom_km=250.0, top_km=550.0)  # reference height 400 km
    walls, inside = (IrregularityField.in_bubble(bubble, 5, r, rms=0.4, spectrum=SPECTRUM) for r in ("walls", "inside"))
    up = np.linspace(-50.0, 50.0, 400)
    for east, w_walls, w_inside in [(0.0, 0.0, 1.0), (50.0, 1.0, 0.5), (75.0, 0.0, 0.0)]:
        full = plane(IrregularityField(5, 0.0, rms=0.4, spectrum=SPECTRUM), east, up) - 1.0
        np.testing.assert_allclose(plane(walls, east, up) - 1.0, w_walls * full, atol=1e-6)
        np.testing.assert_allclose(plane(inside, east, up) - 1.0, w_inside * full, atol=1e-6)


def test_defaults_and_parameters():
    field = IrregularityField(1, 0.0)
    assert isinstance(field, Structure)
    assert (field.rms, field.spectrum.index, field.spectrum.tile_km) == (0.1, 2.25, 80.0)
    params = load_parameters(overrides={"irregularity.rms": 0.2, "irregularity.inner_km": 1.5})
    changed = IrregularityField.from_parameters(params, seed=1, lon_deg=0.0)
    assert (changed.rms, changed.spectrum.inner_km) == (0.2, 1.5)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: IrregularityField(-1, 0.0), "seed"),
        (lambda: IrregularityField(1.5, 0.0), "seed"),
        (lambda: IrregularityField(1, 0.0, rms=0.0), "rms"),
        (lambda: IrregularityField(1, 0.0, region="edge"), "region"),
        (lambda: PowerLawSpectrum(outer_km=1.0, inner_km=2.0), "smaller"),
        (lambda: PowerLawSpectrum(outer_km=100.0, inner_km=0.05), "max_cells"),
        (lambda: PowerLawSpectrum(index=-1.0), "index"),
    ],
)
def test_bad_input(make, message):
    with pytest.raises(InputError, match=message):
        make()
