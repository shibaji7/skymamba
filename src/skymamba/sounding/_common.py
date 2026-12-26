# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Settings from the parameters, and warnings gathered from many calls."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from ..contracts import Medium
from ..errors import ConfigError, GridError, PropagationWarning
from ..parameters import ParameterSet

_NUMBER = re.compile(r"\d[\d.]*(e[+-]?\d+)?")


def positive(params: ParameterSet, key: str) -> float:
    """Return a parameter that must be a positive number."""
    value = params.number(key)
    if not (np.isfinite(value) and value > 0):
        raise ConfigError(f"{key} must be positive, got {value}")
    return value


def require_known(medium: Medium, lat_deg: float, lon_deg: float, time_s: float, what: str) -> None:
    """Refuse a place on the ground where the medium says nothing: beside a grid or outside its times."""
    if not np.isfinite(medium.state(lat_deg, lon_deg, 0.0, time_s).ne_m3):
        raise GridError(f"the {what} ({lat_deg:g}, {lon_deg:g}) at time_s = {time_s:g} is outside the medium")


@contextmanager
def warn_once(stacklevel: int = 4) -> Iterator[None]:
    """Give each kind of package warning once at the end, with the number of times it came: a search traces the same rays many times.

    Texts that differ only in their numbers are one kind.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    seen: dict[tuple[type, str], list[warnings.WarningMessage]] = {}
    for w in caught:
        text = str(w.message)
        kind = _NUMBER.sub("#", text) if issubclass(w.category, PropagationWarning) else text
        seen.setdefault((w.category, kind), []).append(w)
    for (category, _), group in seen.items():
        more = f" (first of {len(group)} such warnings)" if len(group) > 1 else ""
        warnings.warn(f"{group[0].message}{more}", category, stacklevel=stacklevel)


__all__ = ["positive", "require_known", "warn_once"]
