# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Errors, units, contracts, analytic media and the rules of ``skymamba.future``."""

import importlib
import inspect
import pathlib
import pkgutil

import numpy as np
import pytest

import skymamba
from skymamba import contracts, errors, units
from skymamba.contracts import Medium, MediumState, Mode, RayPath, RayStatus, StructureState, ThinLayer, WaveField, thin_layers
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, PerturbedMedium, UniformMedium

ERRORS = [c for _, c in inspect.getmembers(errors, inspect.isclass) if c.__module__ == errors.__name__]


@pytest.mark.parametrize("cls", ERRORS)
def test_every_class_has_the_common_base_and_a_builtin(cls):
    assert issubclass(cls, (errors.PropagationError, errors.PropagationWarning))
    assert cls.__name__ in errors.__all__


def test_builtin_parents_and_messages():
    assert issubclass(errors.GridError, ValueError)
    assert issubclass(errors.ResolutionError, RuntimeError)
    assert 'pip install "skymamba[models]"' in str(errors.MissingDependencyError("pymsis", "models"))
    assert str(errors.MissingParameterError("x is not established")) == "x is not established"


def test_plasma_and_gyro_frequency():
    assert units.plasma_frequency_hz(1.0e12) == pytest.approx(8.9787e6, rel=1e-4)
    assert units.density_from_plasma_frequency_m3(units.plasma_frequency_hz(3e11)) == pytest.approx(3e11)
    assert units.gyrofrequency_hz(-50e-6) == pytest.approx(1.39962e6, rel=1e-4)
    assert units.per_m3_to_per_cm3(units.per_cm3_to_per_m3(7.0)) == pytest.approx(7.0)
    assert units.wavelength_km(299792.458) == pytest.approx(1.0)


MEDIA = [
    UniformMedium(ne_m3=1e11),
    ParabolicLayer(),
    ChapmanLayer(nu_hz=1e3, b_enu_t=(0.0, 2e-5, -4e-5)),
    EpsteinLayer(peak_km=300.0, scale_km=20.0),
]


@pytest.mark.parametrize("m", MEDIA, ids=lambda m: type(m).__name__)
def test_media_derivatives_match_differences(m):
    assert isinstance(m, Medium)
    alt = np.array([[50.0, 230.0, 290.0], [310.0, 350.0, 900.0]])
    s, d = m.state(10.0, 20.0, alt), 1e-4
    slope = (m.state(10.0, 20.0, alt + d).ne_m3 - m.state(10.0, 20.0, alt - d).ne_m3) / (2 * d)
    assert s.grad_ne_m3_km.shape == (2, 3, 3)
    np.testing.assert_allclose(s.grad_ne_m3_km[..., 2], slope, atol=1e-6 * 1e12, rtol=1e-6)
    assert np.isnan(m.state(0.0, 0.0, 1001.0).ne_m3)


class Ripple:
    """factor 1 + 0.1 sin(alt/30 + t/100), and a thin added layer."""

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        _, _, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (lat_deg, lon_deg, alt_km)))
        ph, zero = z / 30 + time_s / 100, np.zeros((*z.shape, 3))
        gf, ga = zero.copy(), zero.copy()
        gf[..., 2] = 0.1 * np.cos(ph) / 30
        add = 1e11 * np.exp(-(((z - 105) / 5) ** 2)) * (1 + time_s / 1000)
        ga[..., 2] = -2 * (z - 105) / 25 * add
        return StructureState(1 + 0.1 * np.sin(ph), gf, 0.1 * np.cos(ph) / 100, add, ga, add / (1 + time_s / 1000) / 1000)


def test_structures_follow_the_product_rule():
    m = PerturbedMedium(ChapmanLayer(), [Ripple(), Ripple()])
    z, t, d = np.array([103.0, 220.0, 330.0]), 50.0, 1e-3
    s = m.state(0.0, 0.0, z, t)
    np.testing.assert_allclose(
        s.grad_ne_m3_km[:, 2], (m.state(0, 0, z + d, t).ne_m3 - m.state(0, 0, z - d, t).ne_m3) / (2 * d), rtol=1e-5
    )
    np.testing.assert_allclose(
        s.dne_dt_m3_s, (m.state(0, 0, z, t + d).ne_m3 - m.state(0, 0, z, t - d).ne_m3) / (2 * d), rtol=1e-5
    )
    with pytest.raises(errors.InputError):
        PerturbedMedium("not a medium", [])


def test_thin_layers_are_declared_and_collected():
    class Patch:
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            raise NotImplementedError

        def thin_layers(self):
            return [ThinLayer(100.0, 110.0, 0.2)]

    f_region = ChapmanLayer(peak_km=300.0, scale_km=50.0)
    both = thin_layers(PerturbedMedium(f_region, [Patch()]))
    assert both == (*thin_layers(f_region), ThinLayer(100.0, 110.0, 0.2))
    assert thin_layers(object()) == thin_layers(UniformMedium()) == ()
    for layer in (f_region, EpsteinLayer(), ParabolicLayer()):
        (t,) = layer.thin_layers()
        ends = layer.state(0.0, 0.0, np.array([t.bottom_km, t.top_km])).ne_m3
        assert t.bottom_km < layer.peak_km < t.top_km and (ends < 0.03 * layer.peak_ne_m3).all()
    for bad in ((110.0, 100.0, 1.0), (100.0, 110.0, 0.0), (100.0, np.nan, 1.0), (100.0, 110.0, 1.0, 0.0)):
        with pytest.raises(errors.InputError, match="ThinLayer"):
            ThinLayer(*bad)


def test_every_public_contract_is_exported():
    own = {n for n, v in vars(contracts).items() if getattr(v, "__module__", "") == contracts.__name__ and not n.startswith("_")}
    assert own <= set(contracts.__all__)


def test_contracts_reject_wrong_shapes():
    a = np.zeros(4)
    with pytest.raises(errors.InputError, match="grad_ne_m3_km"):
        MediumState(a, a, a)
    with pytest.raises(errors.InputError, match="alt_km"):
        RayPath(1e7, Mode.O, RayStatus.GROUND, a, a, np.zeros(3), np.zeros((4, 3)), a, a, a)
    ray = RayPath(1e7, Mode.O, RayStatus.GROUND, a, a, a, np.zeros((4, 3)), a, a, a)
    assert ray.landed
    with pytest.raises(errors.InputError, match="h_a_m"):
        WaveField(1e7, a, a, np.zeros((4, 3), complex), np.zeros(4, complex))


def test_future_holds_only_stubs_that_do_not_exist_yet():
    root = pathlib.Path(skymamba.__file__).parent
    found = [m.name for m in pkgutil.walk_packages([str(root / "future")], "skymamba.future.") if not m.ispkg]
    assert len(found) >= 1
    roadmap = pathlib.Path(__file__).resolve().parents[1] / "ROADMAP.md"
    for name in found:
        module = importlib.import_module(name)
        functions = [f for _, f in inspect.getmembers(module, inspect.isfunction) if f.__module__ == name]
        for f in functions:
            with pytest.raises(errors.NotImplementedYetError):
                f()
        rel = name.removeprefix("skymamba.future.").replace(".", "/")
        assert not (root / f"{rel}.py").exists(), f"{rel} is built: remove its stub"
        assert rel in roadmap.read_text(), f"{rel} is not in ROADMAP.md"


def test_media_take_their_values_by_name_only():
    with pytest.raises(TypeError):
        ChapmanLayer(1e12, 300.0, 50.0)  # type: ignore[misc]
