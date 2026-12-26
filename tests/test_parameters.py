# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Parameters in TOML files."""

import pytest

from skymamba import parameters
from skymamba.errors import ConfigError, MissingParameterError
from skymamba.parameters import Param, ParameterSet, Status, default_parameters, load_parameters

P = ParameterSet(
    {
        "ray.step_km": Param("ray", "step_km", 5.0, "km", Status.ASSUMED, "test"),
        "ray.method": Param("ray", "method", "rk4", "", Status.ASSUMED, "test"),
        "ray.rate": Param("ray", "rate", "TBD", "1/s", Status.UNKNOWN, "not found yet"),
    }
)


@pytest.fixture
def shipped(monkeypatch):
    monkeypatch.setattr(parameters, "default_parameters", lambda: P)


def test_shipped_files_are_complete():
    assert all(p.source and p.status is not Status.OVERRIDE for p in default_parameters().params())


def test_a_user_file_then_overrides(shipped, tmp_path):
    f = tmp_path / "run.toml"
    f.write_text('[ray]\nstep_km = 2\nrate = { value = 1e3, source = "my fit" }\n')
    p = load_parameters(f, {"ray.method": "rk8"})
    assert (p.number("ray.step_km"), p.get("ray.method"), p.get("ray.rate")) == (2.0, "rk8", 1e3)
    assert p.param("ray.step_km").source == "set in run.toml" and p.param("ray.rate").source == "my fit"
    assert p.param("ray.step_km").status is Status.OVERRIDE
    assert P.number("ray.step_km") == 5.0 and p.fingerprint() != P.fingerprint()
    assert "| `ray.step_km` | 2 | km | override |" in p.table_md()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[ray]\nstep = 2", "has ray.step_km"),
        ("[rays]\nstep_km = 2", "section.name"),
        ('[ray]\nstep_km = "2"', "is float"),
        ("[ray]\nstep_km = true", "is float"),
        ('[ray]\nstep_km = { value = 2.0, unit = "m" }', "not converted"),
        ("[ray]\nstep_km = { val = 2.0 }", "needs a value"),
        ("step_km = 2", "inside a"),
        ("[ray", "not valid TOML"),
    ],
)
def test_mistakes_in_a_user_file_are_reported(shipped, tmp_path, text, message):
    f = tmp_path / "bad.toml"
    f.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_parameters(f)


def test_missing_file_unknown_value_and_wrong_kind(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_parameters(tmp_path / "none.toml")
    with pytest.raises(MissingParameterError, match="not found yet"):
        P.get("ray.rate")
    with pytest.raises(ConfigError, match="must be a number"):
        P.number("ray.method")


@pytest.mark.parametrize(
    "entry", ["1.0", '{ value = 1.0, unit = "" }', '{ value = 1.0, unit = "", status = "unknown", source = "x" }']
)
def test_a_shipped_file_must_be_complete(tmp_path, monkeypatch, entry):
    (tmp_path / "a.toml").write_text(f"[s]\nx = {entry}\n")
    monkeypatch.setattr(parameters, "DEFAULTS_DIR", tmp_path)
    with pytest.raises(ConfigError, match=r"s\.x"):
        default_parameters.__wrapped__()
