# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""skymamba: HF radio propagation through a structured ionosphere.

Ray tracing, absorption and full-wave solvers that share one description of the ionosphere (`skymamba.contracts`).
Conventions, everywhere in the package:

- SI units, except distances and heights in km; every name carries its unit (``freq_hz``, ``alt_km``)
- azimuth in degrees clockwise from north; vectors are (east, north, up)
- times are UTC and always given, never "now"
- time dependence exp(+i omega t), so an absorbed wave has a refractive index with a negative imaginary part
"""

from __future__ import annotations

import importlib
from types import ModuleType

from ._version import __version__

_PARTS = (
    "absorption",
    "constants",
    "contracts",
    "errors",
    "fullwave",
    "future",
    "ionosphere",
    "optional",
    "parameters",
    "pharlap",
    "physics",
    "plots",
    "plots3d",
    "raytrace",
    "scintillation",
    "sounding",
    "tools",
    "units",
)
__all__ = ["__version__"]


def __getattr__(name: str) -> ModuleType:
    """Load a part of the package when it is first used, so that ``import skymamba`` stays fast."""
    if name in _PARTS:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the parts as well, for completion in a notebook."""
    return sorted({*globals(), *_PARTS})
