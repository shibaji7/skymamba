# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Absorption along rays made in the test, against closed forms and the first-order identity A = nu/(2c) (P' - P)."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from skymamba.absorption import absorption_along_ray, vertical_absorption
from skymamba.contracts import Mode, RayStatus, ThinLayer
from skymamba.errors import AccuracyWarning, ConfigError, InputError, MissingInputError, ValidityWarning
from skymamba.ionosphere.analytic import ChapmanLayer, EpsteinLayer, ParabolicLayer, UniformMedium
from skymamba.parameters import load_parameters

from .absorption_cases import FP2, basis, db_per_km, density, every, index, straight_ray, trace

F2 = {"peak_ne_m3": density(8e6), "peak_km": 300.0, "scale_km": 50.0}


@dataclass(frozen=True)
class FixedField(UniformMedium):
    """Uniform plasma in a field with one direction in space, so that a straight ray meets it at one angle."""

    b_xyz_t: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        la, lo = np.broadcast_to(lat_deg, s.ne_m3.shape), np.broadcast_to(lon_deg, s.ne_m3.shape)
        b = [basis(a, o) @ np.array(self.b_xyz_t) for a, o in zip(la.ravel(), lo.ravel(), strict=True)]
        return replace(s, b_t=np.reshape(b, (*s.ne_m3.shape, 3)))


@pytest.mark.parametrize("b_xyz", [(5e-5, 0.0, 0.0), (0.0, 0.0, 4e-5), (-2e-5, 3e-5, 2e-5)])
@pytest.mark.parametrize("mode", ["isotropic", "O", "X"])
def test_uniform_slab_oblique(mode, b_xyz):
    f, ne, nu, elevation, azimuth = 7e6, 5e10, 2e6, 25.0, 35.0
    n0 = np.sqrt(1 - FP2 * ne / f**2)
    ray = straight_ray(f, [0.0, 7.0, 180.0, 400.0], elevation, azimuth, n0, lat_deg=12.0, lon_deg=179.0)
    e, a, b = np.radians(elevation), np.radians(azimuth), np.array(b_xyz)
    u = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)]) @ basis(12.0, 179.0)
    theta = np.degrees(np.arccos(u @ b / np.linalg.norm(b)))
    rate = db_per_km(f, index(f, ne, nu, np.linalg.norm(b), theta, mode).imag)
    far_apart = load_parameters(overrides={"ray_absorption.max_spacing_km": 300.0})  # the ray is straight
    out = absorption_along_ray(FixedField(ne_m3=ne, nu_hz=nu, b_xyz_t=b_xyz), ray, mode=Mode(mode), params=far_apart)
    assert np.allclose(out.cumulative_db, rate * ray.ray_length_km, rtol=1e-9)
    assert out.total_db == pytest.approx(400 * rate, rel=1e-9)
    assert (out.non_deviative_db == 0) == (index(f, ne, nu, np.linalg.norm(b), theta, mode).real < 0.9)


@pytest.mark.parametrize(("elevation", "f"), [(15.0, 1.5e7), (40.0, 9e6), (70.0, 7e6), (80.0, 8.05e6)])
def test_group_minus_phase_path_on_the_sphere(elevation, f):
    """For a constant nu, whatever the layer: 8.686 nu/(2c (1 + Z^2)) (P' - P). The ray turns on the sphere, over 250 to 3000 km."""
    nu = 1e3
    m = ChapmanLayer(nu_hz=nu, **F2)
    ray = trace(m, f, elevation)
    z = nu / (2 * np.pi * f)
    exact = 8.685889638 * nu / (2 * 299792.458 * (1 + z * z)) * (ray.group_path_km - ray.phase_path_km)
    out = absorption_along_ray(m, ray)
    assert out.meta["first_order_db"] == pytest.approx(exact[-1], rel=1e-6)
    assert out.total_db == pytest.approx(exact[-1], rel=1e-6)
    assert np.allclose(out.cumulative_db, exact, rtol=1e-6, atol=1e-6 * exact[-1])


def test_first_order_loss_with_many_collisions():
    """The factor 1/(1 + Z^2) is exact: Z = 0.8."""
    f, m = 9e6, ChapmanLayer(nu_hz=0.8 * 2 * np.pi * 9e6, **F2)
    ray = trace(m, f, 40.0)
    exact = 8.685889638 * m.nu_hz / (2 * 299792.458 * 1.64) * (ray.group_path_km[-1] - ray.phase_path_km[-1])
    assert absorption_along_ray(m, ray).meta["first_order_db"] == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("nu", [1e2, 1e4])
def test_vertical_ray_equals_the_vertical_integral(nu):
    """The turning point has n0 = 0 there. Up and down is twice one way."""
    f, m = 5e6, ChapmanLayer(nu_hz=nu, b_enu_t=(0.0, 2e-5, -4.5e-5), **F2)
    ray = trace(m, f, 90.0)
    site = {"lat_deg": 30.0, "lon_deg": 0.0}
    for mode in (Mode.ISOTROPIC, Mode.O):
        out, up = absorption_along_ray(m, ray, mode=mode), vertical_absorption(m, [f], mode=mode, two_way=True, **site)
        assert out.total_db == pytest.approx(up.total_db[0], rel=3e-5)
        assert out.deviative_db == pytest.approx(up.deviative_db[0], rel=3e-5)
        if mode is Mode.ISOTROPIC:
            assert out.meta["first_order_db"] == pytest.approx(up.total_db[0], rel=1e-5)


@pytest.mark.parametrize("mode", [Mode.ISOTROPIC, Mode.O, Mode.X])
def test_spacing_of_the_points_does_not_matter(mode):
    m = ChapmanLayer(nu_hz=1e4, b_enu_t=(1e-5, 2e-5, -4e-5), **F2)
    fine = trace(m, 9e6, 35.0, step_km=1.0)
    expected = absorption_along_ray(m, fine, mode=mode)
    for k, tolerance in ((5, 1e-7), (25, 1e-5)):
        thin = absorption_along_ray(m, every(fine, k), mode=mode)
        assert thin.total_db == pytest.approx(expected.total_db, rel=tolerance)
        assert thin.cumulative_db[1] == pytest.approx(expected.cumulative_db[k], rel=tolerance, abs=1e-9)


@pytest.mark.parametrize("elevation", [90.0, 20.0])
def test_thin_layer_between_two_points(elevation):
    """A sech^2 layer of scale 0.1 km at 95.3 km; the ray has points at 0 and 600 km only. The loss is the vertical one / sin(angle)."""
    f, nu, x0 = 1e7, 1e6, 1e-7
    m = EpsteinLayer(nu_hz=nu, peak_ne_m3=x0 * density(f), peak_km=95.3, scale_km=0.1)
    ray = straight_ray(f, [0.0, 600.0], elevation)
    z = nu / (2 * np.pi * f)
    climb = np.sqrt(1 - (6371.0 / 6466.3 * np.cos(np.radians(elevation))) ** 2)
    expected = db_per_km(f, 0.5 * x0 * z / (1 + z * z) * 0.2) / climb
    tight = load_parameters(overrides={"absorption.abs_tol_db": 1e-14})
    assert absorption_along_ray(m, ray, params=tight).total_db == pytest.approx(expected, rel=1e-5)


def test_cumulative_and_parts():
    m = ChapmanLayer(nu_hz=1e4, b_enu_t=(1e-5, 2e-5, -4e-5), **F2)
    out = absorption_along_ray(m, trace(m, 7e6, 60.0), mode=Mode.O)
    assert out.cumulative_db[0] == 0 and (np.diff(out.cumulative_db) >= 0).all()
    assert out.cumulative_db[-1] == out.total_db
    assert out.deviative_db + out.non_deviative_db == pytest.approx(out.total_db, rel=1e-15)
    assert out.deviative_db > out.non_deviative_db > 0


def test_kinks_and_steep_edges():
    """The density gradient of a parabolic layer jumps at its base; the ray has no point there."""
    f, nu = 9e6, 1e3
    m = ParabolicLayer(nu_hz=nu, peak_ne_m3=density(8e6))
    ray = trace(m, f, 50.0, step_km=1.0)
    exact = 8.685889638 * nu / (2 * 299792.458) * (ray.group_path_km[-1] - ray.phase_path_km[-1])
    assert absorption_along_ray(m, ray).total_db == pytest.approx(exact, rel=1e-6)


def test_ray_that_leaves_through_the_top_or_ends_in_nan():
    m = ChapmanLayer(nu_hz=1e4, top_km=400.0, **F2)
    ray = replace(straight_ray(1e9, np.linspace(0, 400, 9), 90.0), status=RayStatus.PENETRATED)
    whole = absorption_along_ray(m, ray)
    assert whole.meta["points_used"] == 9 and whole.total_db > 0
    longer = replace(straight_ray(1e9, np.linspace(0, 450, 10), 90.0), status=RayStatus.PENETRATED)
    cut = absorption_along_ray(m, longer)  # one point past the edge is normal
    assert cut.total_db == whole.total_db and np.isnan(cut.cumulative_db[-1])
    broken = replace(ray, group_path_km=np.where(np.arange(9) > 6, np.nan, ray.group_path_km))
    part = absorption_along_ray(m, broken)
    assert part.total_db == whole.cumulative_db[6] and np.isnan(part.cumulative_db[7:]).all()
    with pytest.warns(ValidityWarning, match="outside the medium"):
        absorption_along_ray(replace(m, top_km=300.0), ray)


def test_x_wave_that_cannot_follow_the_ray():
    m = ChapmanLayer(nu_hz=1e3, b_enu_t=(0.0, 2e-5, -4.5e-5), **F2)
    ray = trace(m, 5e6, 85.0)
    with pytest.warns(ValidityWarning, match="cannot follow"):
        out = absorption_along_ray(m, ray, mode=Mode.X)
    good = np.isfinite(out.cumulative_db)
    assert np.isnan(out.total_db) and good[:20].all() and not good[ray.alt_km.argmax() :].any()


def test_ray_from_another_medium_is_noticed():
    m = ChapmanLayer(nu_hz=1e3, **F2)
    ray = trace(m, 9e6, 40.0)
    with pytest.warns(ValidityWarning, match="traced in another medium"):
        absorption_along_ray(replace(m, peak_ne_m3=0.95 * m.peak_ne_m3), ray)


def test_time_comes_from_the_ray():
    class Later(ChapmanLayer):
        def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
            s = super().state(lat_deg, lon_deg, alt_km)
            return replace(s, nu_hz=s.nu_hz * (1 + time_s))

    m = Later(nu_hz=1e3, **F2)
    ray = trace(m, 9e6, 40.0)
    now = absorption_along_ray(m, ray).total_db
    assert absorption_along_ray(m, replace(ray, meta={"time_s": 1.0})).total_db == pytest.approx(2 * now, rel=1e-5)
    assert absorption_along_ray(m, replace(ray, meta={"time_s": 1.0}), time_s=0.0).total_db == now


def test_one_point_and_repeated_points():
    m = ChapmanLayer(nu_hz=1e3, **F2)
    assert absorption_along_ray(m, straight_ray(9e6, [0.0], 40.0)).total_db == 0.0
    ray = trace(m, 9e6, 40.0)
    again = every(ray, 1)
    i = np.sort(np.append(np.arange(ray.alt_km.size), 30))
    names = ("lat_deg", "lon_deg", "alt_km", "direction", "ray_length_km", "group_path_km", "phase_path_km")
    again = replace(ray, **{n: getattr(ray, n)[i] for n in names})
    assert absorption_along_ray(m, again).total_db == pytest.approx(absorption_along_ray(m, ray).total_db, rel=1e-12)


def test_bad_input():
    m = ChapmanLayer(nu_hz=1e3, **F2)
    ray = straight_ray(1e9, np.linspace(0, 400, 9), 90.0)
    with pytest.raises(MissingInputError, match="b_t"):
        absorption_along_ray(m, ray, mode=Mode.O)
    with pytest.raises(MissingInputError, match="nu_hz"):
        absorption_along_ray(replace(m, nu_hz=None), ray)
    with pytest.raises(InputError, match="starts outside"):
        absorption_along_ray(m, replace(ray, lat_deg=np.full(9, np.nan)))
    with pytest.raises(InputError, match="must not decrease"):
        absorption_along_ray(m, replace(ray, group_path_km=ray.group_path_km[::-1]))
    with pytest.raises(InputError, match="comes back"):
        absorption_along_ray(replace(m, top_km=320.0), replace(ray, alt_km=np.where(np.arange(9) == 8, 100.0, ray.alt_km)))
    with pytest.warns(AccuracyWarning, match="rel_tol"):
        absorption_along_ray(m, trace(m, 5e6, 60.0), params=load_parameters(overrides={"absorption.max_halvings": 1}))


def test_missing_density_between_two_points():
    class Hole(ChapmanLayer):
        def profile(self, alt_km):
            ne, slope = super().profile(alt_km)
            return np.where((alt_km > 110) & (alt_km < 140), np.nan, ne), slope

    with pytest.raises(InputError, match="between two points"):
        absorption_along_ray(Hole(nu_hz=1e3, **F2), straight_ray(1e9, np.linspace(0, 400, 9), 90.0))


@dataclass(frozen=True)
class Sheet(UniformMedium):
    """An absorbing sheet, level at ``at_km`` or upright at ``at_deg`` of latitude, without tails that would tell it is near."""

    at_km: float = np.nan
    at_deg: float = np.nan
    scale_km: float = 0.002
    declared: bool = True

    def state(self, lat_deg, lon_deg, alt_km, time_s=0.0):
        s = super().state(lat_deg, lon_deg, alt_km, time_s)
        lat, alt = np.broadcast_arrays(lat_deg, alt_km)
        away = alt - self.at_km if np.isfinite(self.at_km) else np.radians(lat - self.at_deg) * 6371
        u = np.clip(away / self.scale_km, -11, 11)
        return replace(s, ne_m3=np.where(np.abs(u) > 10, 0.0, s.ne_m3 / np.cosh(u) ** 2))

    def thin_layers(self):
        if not self.declared:
            return ()
        if np.isfinite(self.at_km):
            return (ThinLayer(self.at_km - 10 * self.scale_km, self.at_km + 10 * self.scale_km, self.scale_km),)
        return (ThinLayer(0.0, 100.0, np.inf, self.scale_km),)


@pytest.mark.parametrize(
    ("where", "elevation", "end_km"),
    [({"at_km": 95.33}, 90.0, 600.0), ({"at_km": 95.41}, 20.0, 600.0), ({"at_deg": 0.9137}, 1.0, 200.0)],
)
def test_declared_layers_are_not_missed(where, elevation, end_km):
    """Four metres thick, met from below and from the side; without the declaration nothing is found."""
    f, nu, x0 = 1e7, 1e6, 1e-5
    z = nu / (2 * np.pi * f)
    sheet = Sheet(ne_m3=x0 * density(f), nu_hz=nu, **where)
    ray = straight_ray(f, [0.0, end_km], elevation)
    if "at_km" in where:
        slant = 1 / np.sqrt(1 - (6371.0 / (6371.0 + sheet.at_km) * np.cos(np.radians(elevation))) ** 2)
    else:  # met at an angle of elevation + latitude to the ground
        beta = np.radians(elevation + sheet.at_deg)
        slant = np.cos(np.radians(elevation)) / np.cos(beta) / np.cos(beta)
    expected = db_per_km(f, 0.5 * x0 * z / (1 + z * z) * 2 * sheet.scale_km) * slant
    tight = load_parameters(overrides={"absorption.abs_tol_db": 1e-14})
    assert absorption_along_ray(sheet, ray, params=tight).total_db == pytest.approx(expected, rel=2e-5)
    assert absorption_along_ray(replace(sheet, declared=False), ray, params=tight).total_db == 0.0


def test_directions_and_spacing_are_checked():
    m = ChapmanLayer(nu_hz=1e3, **F2)
    ray = trace(m, 9e6, 40.0)
    with pytest.raises(InputError, match="unit vectors"):
        absorption_along_ray(m, replace(ray, direction=2 * ray.direction))
    with pytest.raises(InputError, match="against its path"):
        absorption_along_ray(m, replace(ray, direction=-ray.direction))
    with pytest.warns(AccuracyWarning, match="km apart"):
        absorption_along_ray(m, every(ray, 10))
    with pytest.raises(ConfigError, match="turning_n2"):
        absorption_along_ray(m, ray, params=load_parameters(overrides={"ray_absorption.turning_n2_low": 0.9}))
