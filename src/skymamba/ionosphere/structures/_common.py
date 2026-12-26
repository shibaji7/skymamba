# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""What the structures share: defaults from the parameter files, and input checks."""

from __future__ import annotations

import dataclasses
from typing import Any, Self

import numpy as np

from ...errors import InputError
from ...parameters import ParameterSet, default_parameters


def shipped(key: str) -> Any:
    """Dataclass field whose default is the parameter ``section.name``."""
    return dataclasses.field(default_factory=lambda: default_parameters().number(key), metadata={"parameter": key})


class FromParameters:
    """Adds `from_parameters` to a dataclass whose fields were made with `shipped`."""

    @classmethod
    def from_parameters(cls, params: ParameterSet, **values: Any) -> Self:
        """Build it with the defaults taken from ``params``, for example from `skymamba.parameters.load_parameters`.

        Parameters
        ----------
        params
            Parameters, with the user's changes.
        **values
            Arguments of the class; they win over ``params``.
        """
        made: dict[str, Any] = {}
        for f in dataclasses.fields(cls):  # type: ignore[arg-type]
            if "parameter" in f.metadata:
                made[f.name] = params.number(f.metadata["parameter"])
            elif "part" in f.metadata:
                made[f.name] = f.metadata["part"].from_parameters(params)
        return cls(**(made | values))


def require_finite(owner: object, *names: str) -> None:
    """Raise `InputError` unless these attributes are finite numbers."""
    for name in names:
        value = getattr(owner, name)
        if not (isinstance(value, int | float | np.number) and np.isfinite(value)):
            raise InputError(f"{type(owner).__name__}.{name} must be a finite number, got {value!r}")


def require_positive(owner: object, *names: str) -> None:
    """Raise `InputError` unless these attributes are finite and above zero."""
    require_finite(owner, *names)
    for name in names:
        if getattr(owner, name) <= 0.0:
            raise InputError(f"{type(owner).__name__}.{name} must be positive, got {getattr(owner, name)!r}")


def require_seed(owner: object) -> None:
    """Raise `InputError` unless ``owner.seed`` is a whole number, not negative."""
    seed = getattr(owner, "seed")  # noqa: B009 (the attribute is not known to the type checker)
    if not isinstance(seed, int | np.integer) or seed < 0:
        raise InputError(f"{type(owner).__name__}.seed must be a whole number, not negative, got {seed!r}")


def require_within(owner: object, name: str, low: float, high: float) -> None:
    """Raise `InputError` unless ``low <= attribute <= high``."""
    require_finite(owner, name)
    if not low <= getattr(owner, name) <= high:
        raise InputError(f"{type(owner).__name__}.{name} must be between {low:g} and {high:g}, got {getattr(owner, name)!r}")
