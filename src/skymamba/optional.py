# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Optional packages: imported when first used, and installed only if the user has asked for that.

Without a setting, a missing package raises `skymamba.errors.MissingDependencyError`, which names the command to run. With the environment
variable ``SKYMAMBA_AUTO_INSTALL=1`` the package is installed with pip into the running Python, and then imported. Only packages that
skymamba itself lists as an extra can be installed this way, in the versions it asks for.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
import warnings
from types import ModuleType

from .errors import MissingDependencyError, PropagationWarning

AUTO_INSTALL = "SKYMAMBA_AUTO_INSTALL"
_LISTED_AS: dict[str, str] = {}
"""Packages that are installed under another name than they are imported."""


def optional_import(module: str, extra: str) -> ModuleType:
    """Import ``module``, which the extra ``extra`` brings.

    Parameters
    ----------
    module
        Name to import, for example ``"pymsis"`` or ``"PyIRI.main_library"``.
    extra
        Name of the extra in ``pyproject.toml``, for example ``"models"``.

    Raises
    ------
    MissingDependencyError
        If the package is not installed, and automatic installation is off or failed.
    """
    package = module.partition(".")[0]
    if importlib.util.find_spec(package) is None:
        if os.environ.get(AUTO_INSTALL, "").strip().lower() not in {"1", "true", "yes", "on"}:
            raise MissingDependencyError(package, extra)
        _install(package, extra)
    return importlib.import_module(module)


def _requirement(package: str, extra: str) -> str | None:
    """Return the requirement (with its version limits) that skymamba lists for the package under this extra."""
    package = _LISTED_AS.get(package, package)
    for line in importlib.metadata.requires("skymamba") or []:
        spec, _, marker = line.partition(";")
        name = re.match(r"[A-Za-z0-9._-]+", spec)
        if (
            name
            and name.group(0).lower() == package.lower()
            and re.search(rf"""extra\s*==\s*['"]{re.escape(extra)}['"]""", marker)
        ):
            return spec.strip()
    return None


def _install(package: str, extra: str) -> None:
    spec = _requirement(package, extra)
    if spec is None:
        raise MissingDependencyError(package, extra)
    warnings.warn(f"installing {spec} into {sys.prefix}, because {AUTO_INSTALL} is set", PropagationWarning, stacklevel=3)
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet", spec]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    importlib.invalidate_caches()
    if done.returncode != 0 or importlib.util.find_spec(package) is None:
        reason = (done.stderr.strip().splitlines() or ["pip gave no reason"])[-1]
        raise MissingDependencyError(package, extra) from RuntimeError(f"pip could not install {spec}: {reason}")


__all__ = ["AUTO_INSTALL", "optional_import"]
