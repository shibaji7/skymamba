# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""MSIS, PyIRI and the collision rates built on them."""

import datetime as dt

import numpy as np
import pytest

from skymamba.errors import InputError, MissingDependencyError, MissingInputError
from skymamba.ionosphere.collisions import collision_rate_hz, with_collisions
from skymamba.ionosphere.models.common import ModelGrid
from skymamba.ionosphere.models.iri import iri_grid, iri_medium
from skymamba.ionosphere.models.msis import add_msis, msis_atmosphere
from skymamba.units import density_from_plasma_frequency_m3

NOON = dt.datetime(2024, 3, 20, 18)
INDICES = {"f107": 150.0, "f107a": 145.0, "ap": 8.0}


def test_msis_near_the_us_standard_atmosphere():
    """U.S. Standard Atmosphere 1976, table VIII: at 100 km N2 9.210e18, O2 2.151e18, O 4.298e17 m^-3 and 195.08 K."""
    pytest.importorskip("pymsis")
    lat = np.array([45.0])
    days = [dt.datetime(2009, m, 15, h) for m in range(1, 13) for h in (0, 12)]
    a = msis_atmosphere(days, lat, [0.0], [100.0], f107=150, f107a=150, ap=4)
    assert a.densities_m3["n2_m3"].mean() == pytest.approx(9.210e18, rel=0.3)
    assert a.densities_m3["o2_m3"].mean() == pytest.approx(2.151e18, rel=0.3)
    assert a.densities_m3["o_m3"].mean() == pytest.approx(4.298e17, rel=0.5)
    assert a.tn_k.mean() == pytest.approx(195.08, rel=0.1)


def test_msis_is_what_pymsis_gives_point_by_point():
    """The order of the axes, and the gases in their places."""
    pymsis = pytest.importorskip("pymsis")
    lat, lon, alt = [-20.0, 10.0, 60.0], [0.0, 120.0], [40.0, 110.0, 300.0, 500.0]
    times = [NOON, NOON + dt.timedelta(hours=7)]
    a = msis_atmosphere(times, lat, lon, alt, **INDICES)
    assert a.tn_k.shape == (2, 3, 2, 4)
    for i, j, k, n in ((0, 0, 1, 1), (1, 2, 0, 2), (1, 1, 1, 3)):
        one = pymsis.calculate(np.datetime64(times[i]), lon[k], lat[j], alt[n], 150.0, 145.0, [[8.0] * 7]).ravel()
        got = [a.densities_m3[g][i, j, k, n] for g in ("n2_m3", "o2_m3", "o_m3", "he_m3", "h_m3")]
        np.testing.assert_allclose([*got, a.tn_k[i, j, k, n]], [*one[1:6], one[10]], rtol=1e-6)
    assert (a.densities_m3["o_m3"][..., 0] == 0).all()  # none at 40 km


def test_msis_needs_its_indices():
    with pytest.raises(InputError, match="ap must be"):
        msis_atmosphere([NOON], [0], [0], [100], f107=150, f107a=150, ap=[1, 2])
    with pytest.raises(InputError, match="finite"):
        msis_atmosphere([NOON], [0], [0], [100], f107=np.nan, f107a=150, ap=4)


def test_msis_uses_the_seven_storm_values():
    """What pymsis gives in its storm mode, which is the only one that reads more than the first value."""
    pymsis = pytest.importorskip("pymsis")
    storm = [15.0, 300, 300, 300, 300, 300, 300]
    t = msis_atmosphere([NOON, NOON], [45.0], [0.0], [300.0, 500.0], f107=150, f107a=120, ap=storm).tn_k
    one = pymsis.calculate(np.datetime64(NOON), 0.0, 45.0, [300.0, 500.0], 150.0, 120.0, [storm], geomagnetic_activity=-1)
    np.testing.assert_allclose(t[:, 0, 0], np.broadcast_to(one.reshape(2, -1)[:, 10], (2, 2)), rtol=1e-6)
    quiet = msis_atmosphere([NOON], [45.0], [0.0], [300.0], f107=150, f107a=120, ap=15).tn_k
    assert t[0, 0, 0, 0] > quiet[0, 0, 0, 0] + 200  # a storm heats the thermosphere by hundreds of kelvin


def test_msis_takes_one_ap_of_any_number_type():
    pytest.importorskip("pymsis")
    t = [
        msis_atmosphere([NOON], [0], [0], [300], f107=150, f107a=120, ap=a).tn_k.item()
        for a in (15.0, 15, np.float32(15), np.int64(15), np.array(15.0))
    ]
    assert len(set(t)) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"f107": -10}, "f107=-10"),
        ({"f107a": 0}, "f107a=0"),
        ({"f107": 150e-22}, "solar flux units"),
        ({"ap": -5}, "ap=-5"),
        ({"ap": [15, 300, 300, -1, 300, 300, 300]}, "not negative"),
        ({"ap": [[15] * 7]}, "one number or 7"),
        ({"ap": "quiet"}, "one number or 7"),
    ],
)
def test_msis_refuses_indices_that_cannot_be(change, message):
    with pytest.raises(InputError, match=message):
        msis_atmosphere([NOON], [0], [0], [300], **{**INDICES, **change})


@pytest.mark.parametrize(("place", "message"), [(([95], [0], [300]), "lat_deg"), (([0], [0], [300e3]), "metres")])
def test_models_refuse_places_that_cannot_be(place, message):
    with pytest.raises(InputError, match=message):
        msis_atmosphere([NOON], *place, **INDICES)
    with pytest.raises(InputError, match=message):
        iri_grid([NOON], *place, f107=100)


def model_grid(**kw):
    shape = (1, 2, 2, 3)
    return ModelGrid(
        "TEST",
        NOON,
        np.zeros(1),
        np.array([0.0, 10]),
        np.array([0.0, 10]),
        np.array([90.0, 110, 300]),
        np.full(shape, 1e11),
        **kw,
    )


def test_msis_fills_only_what_is_missing():
    pytest.importorskip("pymsis")
    own = np.full((1, 2, 2, 3), 7e17)
    own[..., 0] = np.nan
    g = add_msis(model_grid(neutrals={"n2_m3": own}), **INDICES)
    msis = msis_atmosphere([NOON], g.lat_deg, g.lon_deg, g.alt_km, **INDICES)
    assert (g.neutrals["n2_m3"][..., 1:] == 7e17).all()
    np.testing.assert_array_equal(g.neutrals["n2_m3"][..., 0], msis.densities_m3["n2_m3"][..., 0])
    np.testing.assert_array_equal(g.tn_k, msis.tn_k)


def stand_in(te_k, *, n2_m3, o2_m3, o_m3, he_m3, h_m3, params):
    assert params is None
    return te_k * (n2_m3 + 2 * o2_m3 + 3 * o_m3 + 4 * he_m3 + 5 * h_m3)


def test_collision_functions_get_the_right_arrays():
    one = np.ones((1, 2, 2, 3))
    te = 300 * one
    te[..., 0] = np.nan  # not known there: the neutral temperature takes its place
    g = model_grid(te_k=te, tn_k=200 * one, neutrals={"n2_m3": one, "o2_m3": 10 * one, "he_m3": 100 * one})
    nu = collision_rate_hz(g, stand_in)
    np.testing.assert_allclose(nu[0, 0, 0], np.array([200, 300, 300]) * 421)
    ions = with_collisions(g, stand_in, lambda ni_m3, te_k, *, params: ni_m3 / te_k)
    np.testing.assert_allclose(ions.nu_hz - nu, 1e11 / np.array([200, 300, 300]) * one)
    np.testing.assert_allclose(ions.to_medium().state(5, 5, 110).nu_hz, ions.nu_hz[0, 0, 0, 1])


def test_collisions_refuse_missing_input():
    one = np.ones((1, 2, 2, 3))
    with pytest.raises(MissingInputError, match="no temperature"):
        collision_rate_hz(model_grid(), stand_in)
    with pytest.raises(MissingInputError, match="no o2_m3"):
        collision_rate_hz(model_grid(tn_k=one, neutrals={"n2_m3": one}), stand_in)
    with pytest.raises(MissingInputError, match="NaN"):
        collision_rate_hz(model_grid(tn_k=one, neutrals={"n2_m3": one * np.nan, "o2_m3": one}), stand_in)
    with pytest.raises(InputError, match="returned shape"):
        collision_rate_hz(model_grid(tn_k=one, neutrals={"n2_m3": one, "o2_m3": one}), lambda te_k, **kw: np.zeros(3))


def test_iri_is_what_pyiri_gives_and_has_the_size_of_an_ionosphere():
    sh = pytest.importorskip("PyIRI.sh_library")
    lat, lon, alt = np.array([-15.0, 40.0]), np.array([0.0, 100.0, 260.0]), np.arange(90.0, 601, 10)
    times = [NOON, dt.datetime(2024, 3, 21, 6)]  # two days
    g = iri_grid(times, lat, lon, alt, f107=140.0)
    assert g.ne_m3.shape == (2, 2, 3, 52) and g.time_s.tolist() == [0, 12 * 3600]
    glat, glon = (v.ravel() for v in np.meshgrid(np.arange(-90, 91, 5.0), np.arange(-180, 180, 5.0), indexing="ij"))
    for n, (day, hour) in enumerate(((20, 18.0), (21, 6.0))):  # the whole globe at once, as PyIRI is meant to be run
        f2, *_, edp = sh.IRI_density_1day(2024, 3, day, hour, glon, glat, alt, 140.0, old_output=True)
        for i, j in ((0, 1), (1, 2)):
            at = np.flatnonzero((glat == lat[i]) & (glon == [0, 100, -100][j]))[0]
            np.testing.assert_allclose(g.ne_m3[n, i, j], edp[0, :, at], rtol=1e-5)
    peak = g.ne_m3[1, 0, 1].max()  # afternoon at low latitude, high solar activity
    assert 5e11 < peak < 5e12
    assert peak == pytest.approx(
        float(density_from_plasma_frequency_m3(f2["fo"][0, np.flatnonzero((glat == -15) & (glon == 100))[0]] * 1e6)), rel=0.02
    )  # MHz to m^-3
    m = iri_medium(times, lat, lon, alt, f107=140.0)
    assert m.state(40, -100, 300).ne_m3 == pytest.approx(g.ne_m3[0, 1, 2, 21])


def test_iri_at_a_point_does_not_depend_on_the_rest_of_the_request():
    pytest.importorskip("PyIRI")
    alt, noon = np.arange(90.0, 401, 10), dt.datetime(2020, 4, 15, 12)
    get = lambda times, lat, lon: iri_grid(times, lat, lon, alt, f107=120.0)  # noqa: E731
    alone = get([noon], [40.0], [90.0]).ne_m3[0, 0, 0]
    assert alone[4] == pytest.approx(1.9e10, rel=0.05)  # 130 km: the value found with a global grid
    region = get([noon], [30.0, 40.0, 50.0], [80.0, 90.0, 100.0]).ne_m3[0, 1, 1]
    globe = get([noon], np.arange(-90, 91, 10.0), np.arange(0, 360, 15.0)).ne_m3[0, 13, 6]
    earlier = get([noon - dt.timedelta(hours=6), noon], [40.0], [90.0]).ne_m3[1, 0, 0]
    next_day = get([noon - dt.timedelta(hours=18), noon, noon + dt.timedelta(days=1)], [40.0], [90.0]).ne_m3[1, 0, 0]
    turned = get([noon], [40.0], [450.0]).ne_m3[0, 0, 0]
    for other in (region, globe, earlier, next_day, turned):
        np.testing.assert_allclose(other, alone, rtol=1e-9)


def test_iri_bad_input():
    with pytest.raises(InputError, match="f107"):
        iri_grid([NOON], [0, 1], [0, 1], [100, 200], f107=-70)
    with pytest.raises(InputError, match="f107"):
        iri_grid([NOON], [0, 1], [0, 1], [100, 200], f107=0)
    with pytest.raises(InputError, match="increasing"):
        iri_grid([NOON, NOON], [0, 1], [0, 1], [100, 200], f107=100)
    with pytest.raises(InputError, match="increasing"):
        iri_grid([], [0, 1], [0, 1], [100, 200], f107=100)


def test_no_optional_package_is_imported_by_the_modules():
    import subprocess
    import sys

    names = ["msis", "iri", "sami", "waccm", "gemini", "gitm", "wamipe", "common"]
    code = (
        "import sys;"
        + "".join(f"import skymamba.ionosphere.models.{n};" for n in names)
        + "import skymamba.ionosphere.magnetic_field, skymamba.ionosphere.collisions, skymamba.ionosphere.structures.wave;"
        + "print({'pymsis','PyIRI','xarray','netCDF4','h5py','pandas','matplotlib'} & set(sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "set()"


def test_a_missing_package_is_named(monkeypatch):
    import importlib.util

    monkeypatch.delenv("SKYMAMBA_AUTO_INSTALL", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(MissingDependencyError, match="PyIRI is needed"):
        iri_grid([NOON], [0, 1], [0, 1], [100, 200], f107=100)
