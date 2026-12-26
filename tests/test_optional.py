# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Optional packages and lazy loading."""

import subprocess
import sys
import types

import pytest

from skymamba import optional
from skymamba.errors import MissingDependencyError, PropagationWarning


@pytest.fixture
def pip(monkeypatch):
    """Pretend that pymsis is missing until pip has run; record what pip was asked to do."""
    state = types.SimpleNamespace(calls=[], installed=False, code=0)

    def run(command, **_):
        state.calls.append(command)
        state.installed = state.code == 0
        return types.SimpleNamespace(returncode=state.code, stderr="notice\nERROR: no network")

    monkeypatch.setattr(optional.importlib.util, "find_spec", lambda _: object() if state.installed else None)
    monkeypatch.setattr(optional.importlib, "import_module", lambda name: name)
    monkeypatch.setattr(optional.subprocess, "run", run)
    monkeypatch.delenv(optional.AUTO_INSTALL, raising=False)
    return state


def test_nothing_is_installed_unless_asked(pip, monkeypatch):
    for value in (None, "", "0", "no"):
        if value is not None:
            monkeypatch.setenv(optional.AUTO_INSTALL, value)
        with pytest.raises(MissingDependencyError, match=r'pip install "skymamba\[msis\]"'):
            optional.optional_import("pymsis", "msis")
    assert pip.calls == []


def test_installs_the_listed_version_when_asked(pip, monkeypatch):
    monkeypatch.setenv(optional.AUTO_INSTALL, "1")
    with pytest.warns(PropagationWarning, match="installing pymsis"):
        assert optional.optional_import("pymsis", "msis") == "pymsis"
    assert pip.calls[0][:4] == [sys.executable, "-m", "pip", "install"] and pip.calls[0][-1].startswith("pymsis>=")


def test_only_listed_packages_can_be_installed(pip, monkeypatch):
    monkeypatch.setenv(optional.AUTO_INSTALL, "1")
    for package, extra in (("something_else", "msis"), ("pymsis", "plots")):
        with pytest.raises(MissingDependencyError):
            optional.optional_import(package, extra)
    assert pip.calls == []


def test_a_failed_installation_says_why(pip, monkeypatch):
    monkeypatch.setenv(optional.AUTO_INSTALL, "yes")
    pip.code = 1
    with pytest.warns(PropagationWarning), pytest.raises(MissingDependencyError) as e:
        optional.optional_import("pymsis", "msis")
    assert "no network" in str(e.value.__cause__)


def test_an_installed_package_is_just_imported():
    assert optional.optional_import("math", "models").pi > 3


def test_import_is_light_and_parts_load_on_first_use():
    code = (
        "import sys, skymamba; heavy = {'scipy', 'pandas', 'matplotlib', 'xarray', 'pymsis', 'PyIRI', 'netCDF4', 'h5py'};"
        "print(sorted(heavy & set(sys.modules)), skymamba.contracts.Mode.O.value, 'raytrace' in dir(skymamba))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[] O True"
