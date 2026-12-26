# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Readers on small files with the layout of the real ones. `test_real_files.py` runs them on real files."""

import datetime as dt

import numpy as np
import pytest

from skymamba.errors import DataError, GridError, InputError, ValidityWarning
from skymamba.ionosphere.models.common import ModelGrid
from skymamba.ionosphere.models.gemini import read_gemini
from skymamba.ionosphere.models.gitm import read_gitm
from skymamba.ionosphere.models.sami import read_sami
from skymamba.ionosphere.models.waccm import read_waccm
from skymamba.ionosphere.models.wamipe import read_wamipe

from .model_files import KB, LAT, LON, density, gemini_points, on_grid, write

DAY = dt.datetime(2024, 4, 7)
ALT = np.arange(100.0, 501, 25)
NE = on_grid(LAT, LON, ALT)
GROWTH = np.array([1.0, 2.0, 4.0])


def sami_file(path, unit="cm-3", time_unit="hrs"):
    dene = np.moveaxis(NE, 0, -1)[None] * GROWTH[:, None, None, None] * 1e-6  # time, lon, alt, lat
    axes = {"nt": 3, "nl": 6, "ny": len(ALT), "nx": 4}
    return write(
        path,
        axes,
        {
            "alt0": (("ny",), ALT, "km"),
            "lat0": (("nx",), LAT, "degrees"),
            "lon0": (("nl",), LON, "degrees"),
            "dene0": (("nt", "nl", "ny", "nx"), dene, unit),
            "time": (("nt",), np.array([0.0, 0.5, 1.0]), time_unit),
        },
    )


def test_sami(tmp_path):
    f = sami_file(tmp_path / "s.nc")
    g = read_sami(f, DAY, None)
    np.testing.assert_allclose(g.ne_m3, NE * GROWTH[:, None, None, None], rtol=1e-12)
    np.testing.assert_allclose(g.time_s, [0, 1800, 3600])
    when = DAY + dt.timedelta(minutes=37.5)  # a quarter of the way from the second to the third step
    part = read_sami(f, DAY, (when, when))
    assert part.ne_m3.shape[0] == 2
    np.testing.assert_allclose(part.at(when).ne_m3[0], 2.5 * NE, rtol=1e-12)
    assert part.at(when).start == when
    with pytest.raises(InputError, match="covers 2024-04-07 00:00:00 to 2024-04-07 01:00:00"):
        read_sami(f, DAY, (when, DAY + dt.timedelta(hours=2)))
    with pytest.raises(InputError, match="before it starts"):
        read_sami(f, DAY, (when, DAY))


def test_units_are_converted_or_refused(tmp_path):
    with pytest.warns(ValidityWarning, match="check the units"):
        g = read_sami(sami_file(tmp_path / "a.nc", unit="m-3"), DAY, None)
    np.testing.assert_allclose(g.ne_m3[0], NE * 1e-6, rtol=1e-12)
    with pytest.raises(DataError, match="'furlongs'"):
        read_sami(sami_file(tmp_path / "b.nc", unit="furlongs"), DAY, None)
    with pytest.raises(DataError, match="expected hours"):
        read_sami(sami_file(tmp_path / "c.nc", time_unit="days"), DAY, None)


def test_unexpected_files_say_what_was_found(tmp_path):
    (tmp_path / "text.nc").write_text("not netCDF")
    with pytest.raises(DataError, match="cannot read"):
        read_sami(tmp_path / "text.nc", DAY, None)
    other = write(tmp_path / "other.nc", {"x": 2}, {"tec": (("x",), np.zeros(2), "TECU")})
    for read in (lambda f: read_sami(f, DAY, None), lambda f: read_waccm(f, DAY, None), read_gitm):
        with pytest.raises(DataError, match="It holds tec"):
            read(other)
    with pytest.raises(DataError, match="no attribute 'fcst_date'"):
        read_wamipe(other)
    with pytest.raises(InputError, match="no WAM-IPE file"):
        read_wamipe([])
    swapped = write(
        tmp_path / "axes.nc",
        {"nt": 2, "a": 2},
        {n: ((d,), [0.0, 1.0], None) for n, d in (("time", "nt"), ("lat0", "a"), ("lon0", "a"), ("alt0", "a"))}
        | {"dene0": (("nt", "a"), np.zeros((2, 2)), None)},
    )
    with pytest.raises(DataError, match="has the axes"):
        read_sami(swapped, DAY, None)


def waccm_file(path, time=(86100, 0, 300), **extra):
    lev = np.geomspace(1e-9, 1.0, 40)  # hPa, from the top down
    lat, lon, z = np.meshgrid(LAT, LON, 45 + 16 * np.log(1.0 / lev), indexing="ij")
    z = z * (1 + 0.02 * np.sin(np.radians(lat)))  # the levels are not at the same height everywhere
    tn = 200 + z
    e = density(lat, lon, z) * KB * tn / (lev * 100)
    back = lambda a: np.broadcast_to(np.moveaxis(a, -1, 0), (len(time), 40, 4, 6)) * 1.0  # noqa: E731
    dims, axes = {"time": len(time), "lev": 40, "lat": 4, "lon": 6}, ("time", "lev", "lat", "lon")
    rows = np.arange(1.0, len(time) + 1)[:, None, None, None]
    return write(
        path,
        dims,
        {
            "time": (("time",), np.array(time), None),
            "lev": (("lev",), lev, None),
            "lat": (("lat",), LAT, None),
            "lon": (("lon",), LON, None),
            "e": (axes, back(e) * rows, None),
            "T": (axes, back(tn), None),
            "TElec": (axes, back(2 * tn), None),
            "Z3GM": (axes, back(z * 1000), None),
            "O2": (axes, back(0 * z + 0.2), None),
        }
        | extra,
    )


def test_waccm_units_of_pressure_and_time_are_read(tmp_path):
    """Levels in Pa were taken as hPa, which gave 100 times the density, and hours as seconds."""
    netCDF4 = pytest.importorskip("netCDF4")
    day, alt, found = dt.datetime(2017, 8, 21), np.arange(100.0, 300, 20), []
    for name, lev, per_lev, time, per_time in (("a", "hPa", 1.0, "s", 1.0), ("b", "Pa", 100.0, "hours", 1 / 3600)):
        with netCDF4.Dataset(waccm_file(tmp_path / f"{name}.nc", time=(0, 3600, 7200)), "a") as d:
            d["lev"][:], d["lev"].units = per_lev * d["lev"][:], lev
            d["time"][:], d["time"].units = per_time * d["time"][:], time
        found.append(read_waccm(tmp_path / f"{name}.nc", day, None, alt))
    np.testing.assert_allclose(found[1].ne_m3, found[0].ne_m3, rtol=1e-6)
    np.testing.assert_allclose(found[1].time_s, [0, 3600, 7200])
    with netCDF4.Dataset(tmp_path / "a.nc", "a") as d:
        d["lev"].units = "Torr"
    with pytest.raises(DataError, match=r"lev in a\.nc has the unit 'Torr'"):
        read_waccm(tmp_path / "a.nc", day, None, alt)


def test_waccm_mixing_ratio_heights_and_midnight(tmp_path):
    f = waccm_file(tmp_path / "w.nc")
    late = dt.datetime(2017, 8, 21, 15)
    alt = np.arange(100.0, 300, 20)
    g = read_waccm(f, late, None, alt)
    np.testing.assert_allclose(g.time_s, [86100, 86400, 86700])
    np.testing.assert_allclose(
        g.ne_m3[1], 2 * on_grid(LAT, LON, alt), rtol=0.01
    )  # linear between levels 8 km apart: (8/80)^2/4 = 0.3 %
    np.testing.assert_allclose(g.tn_k[0], np.broadcast_to(200 + alt, g.tn_k[0].shape), rtol=1e-9)  # linear in height: exact
    np.testing.assert_allclose(g.te_k, 2 * g.tn_k)
    p = 100 * np.exp(-(alt - 45) / 16)  # at the equator, by the definition of the levels
    assert g.neutrals["o2_m3"][0, 1:3, 0].mean(0) == pytest.approx(0.2 * p / (KB * (200 + alt)), rel=0.05)
    middle = dt.datetime(2017, 8, 21, 23, 57, 30)
    np.testing.assert_allclose(read_waccm(f, late, (middle, middle), alt).at(middle).ne_m3, 1.5 * g.ne_m3[:1], rtol=1e-12)
    whole = read_waccm(f, late, None)
    assert whole.alt_km[0] >= 50 and (np.diff(whole.alt_km) > 0).all() and np.isfinite(whole.ne_m3).all()
    with pytest.raises(InputError, match="every WACCM-X column reaches"):
        read_waccm(f, late, None, np.array([100.0, 900.0]))


def test_waccm_refuses_what_it_does_not_know(tmp_path):
    f = waccm_file(tmp_path / "a.nc", time=(0, 1), time_units=(("time",), np.zeros(2), None))
    import netCDF4

    with netCDF4.Dataset(f, "a") as d:
        d["e"].units = "kg/kg"
    with pytest.raises(DataError, match="expected mol/mol"):
        read_waccm(f, DAY, None)
    with netCDF4.Dataset(f, "a") as d:
        d["Z3GM"][0, 5] = 0.0
    with pytest.raises(DataError, match="do not increase"):
        read_waccm(f, DAY, None)
    with netCDF4.Dataset(f, "a") as d:
        d["time"].units = "days since 2000-01-01"
    with pytest.raises(DataError, match="seconds of the day"):
        read_waccm(f, DAY, None)


def gitm_file(path, alt, alt_unit):
    clock = {"year": 2021, "month": 12, "day": 4, "hour": 7}
    axes = ("time", "alt", "lat", "lon")
    fields = np.moveaxis(NE, -1, 0)[None] * np.array([1.0, 3.0])[:, None, None, None]
    return write(
        path,
        {"time": 2, "alt": len(ALT), "lat": 4, "lon": 6},
        {n: (("time",), np.full(2, v), " ") for n, v in clock.items()}
        | {
            "time": (("time",), np.array([7.0, 7.0 + 2 / 60]), "hours"),
            "minute": (("time",), np.array([0, 2]), " "),
            "alt": (("alt",), alt, alt_unit),
            "glat": (("lat",), LAT, "degrees_north"),
            "glon": (("lon",), LON, "degrees_east"),
            "dene": (axes, fields, "#/m3"),
            "tn": (axes, 0 * fields + 900, "K"),
        },
    )


def test_gitm_netcdf_with_its_wrong_height_unit(tmp_path):
    with pytest.warns(ValidityWarning, match="taken as metres"):
        g = read_gitm(gitm_file(tmp_path / "g.nc", ALT * 1000, "km"))
    np.testing.assert_allclose(g.alt_km, ALT)
    right = read_gitm(gitm_file(tmp_path / "h.nc", ALT * 1000, "m"))
    np.testing.assert_allclose(right.alt_km, ALT)
    when = dt.datetime(2021, 12, 4, 7, 0, 30)
    np.testing.assert_allclose(right.at(when).ne_m3[0], 1.5 * NE, rtol=1e-12)
    assert (right.tn_k == 900).all()
    with pytest.raises(DataError, match="one GITM netCDF"):
        read_gitm([tmp_path / "g.nc", tmp_path / "h.nc"])


def test_gitm_save_files(tmp_path, monkeypatch):
    from skymamba.ionosphere.models import gitm

    store = {
        f"{m}.sav": {
            "itime1": np.array([2023, 10, 14, 8, m, 0], dtype=">i2"),
            "lon": np.radians(LON),
            "lat": np.array([-88.0, -30, 30, 88]),
            "alt": ALT * 1000,
            "eden": np.moveaxis(NE, -1, 0) * (1 + m),
            "temp": np.moveaxis(0 * NE + 800, -1, 0),
        }
        for m in (0, 5)
    }
    monkeypatch.setattr(gitm, "readsav", lambda p: store[p.rsplit("/", 1)[-1]])  # scipy reads these files but cannot write them
    g = read_gitm([tmp_path / "5.sav", tmp_path / "0.sav"])
    np.testing.assert_allclose(g.lon_deg, LON)
    np.testing.assert_allclose(g.lat_deg, [-88, -30, 30, 88])
    np.testing.assert_allclose(g.time_s, [0, 300])
    np.testing.assert_allclose(g.ne_m3[1], 6 * NE)
    with pytest.raises(DataError, match="same time"):
        read_gitm([tmp_path / "0.sav", tmp_path / "0.sav"])
    store["5.sav"]["alt"] = store["5.sav"]["alt"] + 1
    with pytest.raises(DataError, match="different alt_km"):
        read_gitm([tmp_path / "0.sav", tmp_path / "5.sav"])
    store["5.sav"]["eden"] = np.zeros((2, 2, 2))
    with pytest.raises(DataError, match=r"eden in 5\.sav has shape"):
        read_gitm(tmp_path / "5.sav")
    del store["5.sav"]["eden"]
    with pytest.raises(DataError, match="has no eden"):
        read_gitm(tmp_path / "5.sav")
    monkeypatch.undo()
    (tmp_path / "x.sav").write_text("no")
    with pytest.raises(DataError, match="IDL save"):
        read_gitm(tmp_path / "x.sav")


def test_wamipe(tmp_path):
    fields = np.moveaxis(NE, -1, 0).copy()
    te = 0 * fields + 1500
    fields[:2] = te[:2] = 0.0  # IPE's lowest levels are empty
    units = {"electron_density": "m-3", "N2_Density": "m-3", "temp_neutral": "K", "electron_temperature": "K"}
    paths = [
        write(
            tmp_path / f"{hour}.nc",
            {"x03": len(ALT), "x02": 4, "x01": 6},
            {
                "lon": (("x01",), LON, "degrees_east"),
                "lat": (("x02",), LAT, "degrees_north"),
                "alt": (("x03",), ALT, "km"),
            }
            | {n: (("x03", "x02", "x01"), fields if "dens" in n.lower() else te, u) for n, u in units.items()},
            {"fcst_date": stamp},
        )
        for hour, stamp in ((14, "20231014_140000"), (15, "20231014_150000"), (16, "noon"))
    ]
    g = read_wamipe(paths[:2])
    assert g.start == dt.datetime(2023, 10, 14, 14) and g.time_s.tolist() == [0, 3600]
    np.testing.assert_allclose(g.ne_m3[0, ..., 2:], NE[..., 2:])
    assert (g.ne_m3[..., :2] == 0).all()  # no plasma, but temperature and gases are not known
    assert np.isnan(g.te_k[..., :2]).all() and np.isnan(g.neutrals["n2_m3"][..., :2]).all() and (g.tn_k[..., 2:] == 1500).all()
    with pytest.raises(DataError, match="'noon'"):
        read_wamipe(paths[2])


@pytest.mark.parametrize("kind", ["cartesian", "dipole"])
def test_gemini_own_files(tmp_path, kind):
    h5py = pytest.importorskip("h5py")
    lat, lon, alt, theta, phi = gemini_points(kind, n=(9, 120, 61) if kind == "dipole" else (9, 8, 41))
    with h5py.File(tmp_path / "simgrid.h5", "w") as f:
        for name, a in {"glat": lat, "glon": lon, "alt": alt * 1000, "theta": theta, "phi": phi}.items():
            f[name] = a.astype("f4")
    ne = density(lat, lon, alt)
    with h5py.File(tmp_path / "20230210_35487.000000.h5", "w") as f:
        f["nsall"] = np.stack([0.4 * ne, 0.6 * ne, ne]).astype("f4")
        f["Tsall"] = np.stack([0 * ne, 0 * ne, 1000 + alt]).astype("f4")
        f["time/ymd"], f["time/UThour"] = np.array([2023, 2, 10]), np.float64(35487 / 3600)
    to = (
        np.linspace(lat[4].mean() - 0.4, lat[4].mean() + 0.4, 5),
        np.linspace(lon.mean() - 0.5, lon.mean() + 0.5, 4),
        np.arange(120.0, 460, 20),
    )
    g = read_gemini(tmp_path / "20230210_35487.000000.h5", tmp_path / "simgrid.h5", *to)
    assert g.start == dt.datetime(2023, 2, 10, 9, 51, 27)
    np.testing.assert_allclose(g.ne_m3[0], on_grid(*to), rtol=0.01)  # linear, steps of 10-13 km: (13/80)^2/4 = 0.7 %
    np.testing.assert_allclose(g.te_k[0], np.broadcast_to(1000 + to[2], g.te_k[0].shape), rtol=1e-3)
    far = read_gemini(tmp_path / "20230210_35487.000000.h5", tmp_path / "simgrid.h5", [to[0][0], 88.0], to[1], to[2])
    assert np.isnan(far.ne_m3[0, 1]).all() and np.isfinite(far.ne_m3[0, 0]).all()
    with pytest.raises(GridError, match="NaN"):
        far.to_medium()


def test_gemini_flat_files_with_points_left_out_and_another_pole(tmp_path):
    h5py = pytest.importorskip("h5py")
    lat, lon, alt, *_ = (a.ravel()[::2] for a in gemini_points("dipole", pole=(80.31, 287.39), n=(12, 100, 61)))
    keep = (alt > 80) & (alt < 520)
    lat, lon, alt = lat[keep], lon[keep], alt[keep]
    with h5py.File(tmp_path / "coords.mat", "w") as f:
        f["glat"], f["glon"], f["galt"] = (a[None].astype("f4") for a in (lat, lon, alt * 1000))
    names = [tmp_path / f"20170527_{s}.000000.mat" for s in (71520, 71580)]
    for k, name in enumerate(names):
        with h5py.File(name, "w") as f:
            f["nsall"] = ((k + 1) * density(lat, lon, alt))[None].astype("f4")
    to = (
        np.linspace(np.median(lat) - 0.5, np.median(lat) + 0.5, 4),
        np.linspace(np.median(lon) - 0.5, np.median(lon) + 0.5, 3),
        np.arange(120.0, 460, 20),
    )
    g = read_gemini(names, tmp_path / "coords.mat", *to)
    assert g.start == dt.datetime(2017, 5, 27, 19, 52) and g.time_s.tolist() == [0, 60]
    np.testing.assert_allclose(g.ne_m3[1], 2 * on_grid(*to), rtol=0.015)  # steps of 18 km: (18/80)^2/4 = 1.3 %
    with h5py.File(tmp_path / "20170527_1.mat", "w") as f:
        f["nsall"] = np.zeros((1, 5))
    with pytest.raises(DataError, match="do not belong together"):
        read_gemini(tmp_path / "20170527_1.mat", tmp_path / "coords.mat", *to)
    (tmp_path / "20170527_1.mat").rename(tmp_path / "data.mat")
    with pytest.raises(DataError, match="its name is not"):
        read_gemini(tmp_path / "data.mat", tmp_path / "coords.mat", *to)
    with pytest.raises(DataError, match="has no glat"):
        read_gemini(names, names[0], *to)
    with h5py.File(tmp_path / "coords.mat", "a") as f:
        f["glat"][0] = f["glat"][0] + 0.2 * np.sin(np.arange(len(lat)))
    with pytest.raises(DataError, match="not on dipole field lines"):
        read_gemini(names, tmp_path / "coords.mat", *to)
    (tmp_path / "t.h5").write_text("no")
    with pytest.raises(DataError, match="HDF5"):
        read_gemini(names, tmp_path / "t.h5", *to)


def grid(**kw):
    return ModelGrid("TEST", DAY, np.zeros(1), LAT, LON, ALT, NE[None], **kw)


def test_model_grid_region_and_medium():
    g = grid(tn_k=NE[None], neutrals={"n2_m3": NE[None]})
    part = g.region((-40, 40), (-70, 70), (200, 400))
    np.testing.assert_allclose(part.lon_deg, [-60, 0, 60])
    np.testing.assert_allclose(part.ne_m3[0], on_grid([-30, 30], part.lon_deg, part.alt_km))
    assert part.neutrals["n2_m3"].shape == part.tn_k.shape == part.ne_m3.shape
    s = g.to_medium(b_enu_t=(0, 1e-5, 0)).state(30, 60, ALT)
    np.testing.assert_allclose(s.ne_m3, density(30, 60, ALT), rtol=1e-12)
    assert "tn_k, n2_m3" in repr(g) and "TEST" in repr(g)
    with pytest.raises(InputError, match="no TEST grid points"):
        g.region(lat_deg=(1, 2))
    with pytest.raises(InputError, match="outside the times"):
        g.at(DAY + dt.timedelta(1))
    assert g.at(DAY.replace(tzinfo=dt.UTC)) is g
    with pytest.raises(GridError, match="tn_k has shape"):
        grid(tn_k=NE)
    with pytest.raises(InputError, match="unknown neutrals"):
        grid(neutrals={"N2": NE[None]})


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    ("limits", "want"),
    [
        ((170, -170), [170, 180, 190]),
        ((350, 10), [350, 360, 370]),
        ((-10, 10), [-10, 0, 10]),
        ((170, 190), [170, 180, 190]),
        ((0, 20), [0, 10, 20]),
        ((-180, 180), list(range(-180, 180, 10))),
        ((0, 360), list(range(0, 360, 10))),
        ((20, 20), [20]),
        ((90, 80), list(range(90, 441, 10))),
    ],
)
def test_a_region_goes_eastward_across_any_limit(closed, limits, want):
    lon = np.arange(0, 360 + closed, 10.0)
    ne = np.broadcast_to(1e11 * (2 + np.cos(np.radians(lon)))[:, None], (1, 2, len(lon), 3))
    part = ModelGrid("TEST", DAY, np.zeros(1), np.array([0.0, 10]), lon, np.array([100.0, 200, 300]), ne).region(lon_deg=limits)
    np.testing.assert_allclose(part.lon_deg, want)
    np.testing.assert_allclose(part.ne_m3[0, 0, :, 0], 1e11 * (2 + np.cos(np.radians(want))))
    if len(want) > 1:
        assert part.to_medium().state(5, want[1], 200).ne_m3 == pytest.approx(1e11 * (2 + np.cos(np.radians(want[1]))))


def test_model_grid_with_times_gives_a_medium_in_time():
    g = ModelGrid("TEST", DAY, np.array([0.0, 100.0]), LAT, LON, ALT, np.stack([NE, 3 * NE]))
    s = g.to_medium().state(30, 60, 300, time_s=25)
    assert s.ne_m3 == pytest.approx(1.5 * density(30, 60, 300)) and s.dne_dt_m3_s == pytest.approx(0.02 * density(30, 60, 300))
