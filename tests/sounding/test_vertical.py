# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Vertical ionograms with a partly transparent layer, against closed forms and the solvers for thick layers."""

import numpy as np
import pytest
from scipy.optimize import brentq

from skymamba.absorption import vertical_absorption
from skymamba.contracts import Mode
from skymamba.errors import InputError, MissingInputError
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, PerturbedMedium, UniformMedium
from skymamba.raytrace.vertical import ionogram
from skymamba.sounding import blanketing_frequency_hz, vertical_ionogram
from skymamba.sounding.vertical import Slab, WithoutLayer
from skymamba.units import gyrofrequency_hz, plasma_frequency_hz

from ..physics.closed_forms import epstein_reflection_transmission, parabolic_virtual_height_km
from .cases import SITE, with_es

ISO = {"modes": ["isotropic"], **SITE}
F_LAYER = ParabolicLayer(peak_ne_m3=1e12, peak_km=300.0, half_thickness_km=100.0)
SCALE_KM = 0.3


def test_sporadic_e_reflects_and_lets_through_as_the_closed_form_says():
    freqs = np.array([3.95e6, 4.0e6, 4.05e6, 4.1e6, 5e6])
    t = vertical_ionogram(with_es(F_LAYER, scale_km=SCALE_KM), freqs, **ISO)
    exact = np.array([epstein_reflection_transmission(f, 4e6, SCALE_KM) for f in freqs])
    es, f_layer = t.where(layer="Es"), t.where(layer="F")
    np.testing.assert_array_equal(es["freq_hz"], freqs[:-1])  # at 5 MHz the Es echo is weaker than 60 dB
    np.testing.assert_allclose(es["layer_loss_db"], -10 * np.log10(exact[:-1, 0]), atol=0.015)
    np.testing.assert_allclose(f_layer["layer_loss_db"], -20 * np.log10(exact[:, 1]), atol=0.03)
    np.testing.assert_array_equal(t["loss_db"], t["layer_loss_db"])
    assert np.isnan(t["absorption_db"]).all() and t.meta["absorption"] is False
    # far above foEs the F trace is that without the layer, and the integral of the group index through it
    fc = float(plasma_frequency_hz(1e12))
    late = f_layer["virtual_height_km"][-1] - parabolic_virtual_height_km(5e6, fc, 200.0, 100.0)
    x = lambda h: 0.64 / np.cosh(h / SCALE_KM) ** 2  # noqa: E731
    h = np.linspace(-6.0, 6.0, 20001)
    assert late == pytest.approx(np.trapezoid(1 / np.sqrt(1 - x(h)) - 1, h), abs=2e-3)


@pytest.mark.parametrize(("mode", "sign"), [("O", 1.0), ("X", -1.0)])
def test_modes_along_a_vertical_field(mode, sign):
    # along the field n^2 = 1 - X/(1 + Y) and 1 - X/(1 - Y): the closed form with another critical frequency
    b_t = 4.5e-5
    layer = EpsteinLayer(peak_ne_m3=2e11, peak_km=105.0, scale_km=SCALE_KM, b_enu_t=(0.0, 0.0, -b_t))
    fp, fb = float(plasma_frequency_hz(2e11)), float(gyrofrequency_hz(b_t))
    middle = brentq(lambda f: fp**2 / (1 + sign * fb / f) - f**2, 0.5 * fp, 2 * fp)
    freqs = middle + np.array([0.0, 4e4])
    t = vertical_ionogram(layer, freqs, modes=[mode], **SITE)
    exact = [epstein_reflection_transmission(f, fp / np.sqrt(1 + sign * fb / f), SCALE_KM)[0] for f in freqs]
    np.testing.assert_allclose(t["layer_loss_db"], -10 * np.log10(exact), atol=0.015)
    assert set(t["mode"]) == {mode}


def test_a_thick_layer_gives_the_virtual_heights_and_losses_of_the_other_solvers():
    medium = with_es(ChapmanLayer(nu_hz=2e4, b_enu_t=(0.0, 3.5e-5, -2.5e-5)), scale_km=2.0)
    freqs = [3.0e6, 3.6e6]
    t = vertical_ionogram(medium, freqs, **SITE)
    rays = ionogram(medium, freqs, **SITE)
    np.testing.assert_allclose(t["virtual_height_km"], rays.virtual_height_km.ravel(), atol=0.02)
    np.testing.assert_allclose(t["reflection_height_km"], rays.reflection_height_km.ravel(), atol=1e-9)
    loss = [vertical_absorption(medium, freqs, **SITE, mode=m, two_way=True).total_db for m in (Mode.O, Mode.X)]
    np.testing.assert_allclose(t["loss_db"], np.ravel(loss), atol=0.03)
    np.testing.assert_allclose(t["loss_db"], t["layer_loss_db"] + t["absorption_db"])


def test_blanketing_frequency():
    medium = with_es(F_LAYER, scale_km=SCALE_KM)
    exact = brentq(lambda f: -20 * np.log10(epstein_reflection_transmission(f, 4e6, SCALE_KM)[1]) - 20.0, 3.5e6, 4e6)
    assert blanketing_frequency_hz(medium, **SITE, mode="isotropic") == pytest.approx(exact, rel=1e-4)
    small = blanketing_frequency_hz(medium, **SITE, mode="isotropic", loss_db=1.0)
    assert small > 4e6 > exact
    t = vertical_ionogram(medium, [exact - 1e4, exact + 1e4], **ISO, max_layer_loss_db=20.0)
    assert t.where(layer="F")["freq_hz"].tolist() == [exact + 1e4]
    assert np.isnan(blanketing_frequency_hz(F_LAYER, **SITE, mode="isotropic"))


def test_without_a_thin_layer_it_is_the_usual_ionogram():
    medium = ChapmanLayer(nu_hz=1e4, b_enu_t=(0.0, 3.5e-5, -2.5e-5))
    freqs = [4e6, 7e6, 12e6]
    t, rays = vertical_ionogram(medium, freqs, **SITE), ionogram(medium, freqs, **SITE)
    np.testing.assert_allclose(t["virtual_height_km"], rays.virtual_height_km[:, :2].ravel())
    loss = vertical_absorption(medium, freqs, **SITE, mode=Mode.O, two_way=True).total_db
    np.testing.assert_allclose(t.where(mode="O")["loss_db"], loss[:2])
    assert set(t["layer"]) == {"F"} and (t["layer_loss_db"] == 0).all() and t.meta["thin_layer_km"] is None


def test_a_dense_background_hides_the_thin_layer():
    # foE is 2.8 MHz at 110 km; the thin layer sits above it at 125 km
    e_and_f = PerturbedMedium(ChapmanLayer(peak_ne_m3=1e11, peak_km=110.0, scale_km=6.0), [])
    t = vertical_ionogram(with_es(e_and_f, height_km=125.0), [2e6, 3.5e6], **ISO)
    assert list(zip(t["freq_hz"], t["layer"], strict=True)) == [(2e6, "E"), (3.5e6, "Es")]
    # inside the E layer, at a frequency that the background turns there: one echo only
    t = vertical_ionogram(with_es(e_and_f, height_km=106.0), [2.7e6], **ISO)
    assert t["layer"].tolist() == ["Es"]


def test_several_hops():
    medium = with_es(ChapmanLayer(nu_hz=1e4))
    one, two = (vertical_ionogram(medium, [4.05e6], **ISO, hops=n) for n in (1, 2))
    assert two["hops"].tolist() == [1, 1, 2, 2] and two["layer"].tolist() == ["Es", "F"] * 2
    np.testing.assert_allclose(two["virtual_height_km"][2:], 2 * one["virtual_height_km"])
    np.testing.assert_allclose(two["loss_db"][2:], 2 * one["loss_db"] + 3.0)  # vertical_sounding.ground_loss_db


def test_no_reflection_is_an_empty_table():
    assert len(vertical_ionogram(UniformMedium(), [3e6, 5e6], **ISO)) == 0
    assert len(vertical_ionogram(F_LAYER, [12e6], **ISO)) == 0
    assert len(vertical_ionogram(F_LAYER, [], **ISO)) == 0


def test_cut_out_layer_is_a_medium_with_its_own_gradient():
    whole = with_es(ChapmanLayer(peak_ne_m3=1e11, peak_km=110.0, scale_km=6.0, nu_hz=1e3))
    cut = WithoutLayer(whole, Slab(104.0, 105.0, 106.0))
    h, step = np.linspace(100.0, 110.0, 41) + 0.01, 1e-4
    m, up, down = (cut.state(40.0, -80.0, h + d) for d in (0.0, step, -step))
    np.testing.assert_allclose(m.grad_ne_m3_km[:, 2], (up.ne_m3 - down.ne_m3) / (2 * step), rtol=1e-5)
    assert m.ne_m3.max() < 1.01e11 and cut.thin_layers() == whole.thin_layers()
    outside = (h < 104.0) | (h > 106.0)
    np.testing.assert_array_equal(m.ne_m3[outside], whole.state(40.0, -80.0, h[outside]).ne_m3)


def test_bad_arguments():
    for bad, message in (({"hops": 0}, "hops"), ({"modes": []}, "modes"), ({"lat_deg": 95.0}, "position")):
        with pytest.raises(InputError, match=message):
            vertical_ionogram(F_LAYER, [3e6], **(ISO | bad))
    with pytest.raises(InputError, match="Medium"):
        vertical_ionogram(None, [3e6], **ISO)
    with pytest.raises(InputError, match="loss_db"):
        blanketing_frequency_hz(F_LAYER, **SITE, loss_db=0.0)
    with pytest.raises(MissingInputError, match="magnetic field"):
        vertical_ionogram(F_LAYER, [3e6], **SITE)
    with pytest.raises(InputError, match="is zero"):
        vertical_ionogram(with_es(ChapmanLayer(b_enu_t=(0.0, 0.0, 0.0))), [3e6], **SITE)
