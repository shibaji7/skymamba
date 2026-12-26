# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Parameters in TOML files: each number carries its unit, status and source.

The shipped files are in ``skymamba/defaults/``, one per part of the package, and hold every physical coefficient and every default
setting of a solver. A user file changes any of them:

.. code-block:: toml

    [collision]
    nu_en_n2_a = 2.33e-17                       # a bare value replaces the default

    [ray3d]
    max_step_km = { value = 2.0, source = "convergence test for my bubble" }

.. code-block:: python

    params = load_parameters("my_run.toml", overrides={"ray3d.max_step_km": 1.0})

Functions that use parameters take ``params=None``, which means `default_parameters`. The same pattern is used in SCUBAS and SQUITTER.

Statuses: ``sourced`` (read in the document the source names), ``assumed`` (a choice; the source says why), ``unknown`` (the value is
``"TBD"`` and using it raises `skymamba.errors.MissingParameterError`), ``override`` (changed by the user).
"""

from __future__ import annotations

import enum
import functools
import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .errors import ConfigError, MissingParameterError

TBD = "TBD"
DEFAULTS_DIR = Path(__file__).with_name("defaults")
_FIELDS = {"value", "unit", "status", "source"}


class Status(enum.StrEnum):
    """How well a value is established."""

    SOURCED = "sourced"
    ASSUMED = "assumed"
    UNKNOWN = "unknown"
    OVERRIDE = "override"


@dataclass(frozen=True)
class Param:
    """One parameter with its unit, status and source."""

    section: str
    name: str
    value: Any
    unit: str
    status: Status
    source: str

    @property
    def key(self) -> str:
        """``section.name``, as used in overrides and messages."""
        return f"{self.section}.{self.name}"

    def require(self) -> Any:
        """Return the value; raise if it is not established."""
        if self.value == TBD:
            raise MissingParameterError(f"{self.key} [{self.unit}] is not established: {self.source}")
        return self.value


class ParameterSet:
    """Parameters grouped in sections. It never changes: `with_overrides` returns a new set."""

    def __init__(self, params: Mapping[str, Param]) -> None:
        self._params = dict(params)

    def param(self, key: str) -> Param:
        """Return the full `Param` of ``section.name``."""
        try:
            return self._params[key]
        except KeyError as e:
            raise ConfigError(f"no parameter {key!r}; {self._hint(key)}") from e

    def get(self, key: str) -> Any:
        """Return the value of ``section.name``; raise if it is not established."""
        return self.param(key).require()

    def number(self, key: str) -> float:
        """Return the value of ``section.name`` as a float."""
        value = self.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{key} must be a number, got {value!r}")
        return float(value)

    def params(self) -> list[Param]:
        """Return every parameter, in file order."""
        return list(self._params.values())

    def with_overrides(self, overrides: Mapping[str, Any]) -> ParameterSet:
        """Return a copy with ``{"section.name": value}`` changed."""
        out = dict(self._params)
        for key, value in overrides.items():
            out[key] = _changed(self.param(key), {"value": value}, "changed in code")
        return ParameterSet(out)

    def table_md(self) -> str:
        """Return the parameters as a Markdown table."""
        rows = ["| Parameter | Value | Unit | Status | Source |", "|---|---|---|---|---|"]
        rows += [f"| `{p.key}` | {p.value} | {p.unit} | {p.status.value} | {p.source} |" for p in self.params()]
        return "\n".join(rows)

    def fingerprint(self) -> str:
        """Return a short hash of all values, to record with a result."""
        text = json.dumps([(p.key, p.value) for p in sorted(self.params(), key=lambda p: p.key)], default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def _hint(self, key: str) -> str:
        section = key.partition(".")[0]
        names = [k for k in self._params if k.startswith(section + ".")]
        return f"[{section}] has {', '.join(names)}" if names else "write it as 'section.name'"


def _changed(old: Param, new: Mapping[str, Any], where: str) -> Param:
    value = new["value"]
    number = (int, float)
    if old.value != TBD and type(value) is not type(old.value) and not (_is(value, number) and _is(old.value, number)):
        raise ConfigError(f"{old.key} is {type(old.value).__name__}, got {value!r}")
    if new.get("unit", old.unit) != old.unit:
        raise ConfigError(f"{old.key} is in {old.unit!r}, got {new['unit']!r}: units are not converted")
    return replace(old, value=value, status=Status.OVERRIDE, source=str(new.get("source", where)))


def _is(value: Any, kinds: tuple[type, ...]) -> bool:
    return isinstance(value, kinds) and not isinstance(value, bool)


def read_toml(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read a TOML file of ``[section]`` tables."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read the parameter file {path}: {e.strerror}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from e
    for section, entries in data.items():
        if not isinstance(entries, dict):
            raise ConfigError(f"{path}: {section} must be inside a [section]")
    return data


def _shipped(path: Path) -> dict[str, Param]:
    out = {}
    for section, entries in read_toml(path).items():
        for name, raw in entries.items():
            if not isinstance(raw, dict) or set(raw) != _FIELDS:
                raise ConfigError(f"{path.name}: {section}.{name} needs exactly {', '.join(sorted(_FIELDS))}")
            p = Param(section, name, raw["value"], raw["unit"], Status(raw["status"]), raw["source"])
            if (p.status is Status.UNKNOWN) != (p.value == TBD) or not p.source:
                raise ConfigError(f"{path.name}: {p.key}: 'unknown' goes with {TBD!r}, and every value needs a source")
            out[p.key] = p
    return out


@functools.cache
def default_parameters() -> ParameterSet:
    """Return the shipped parameters."""
    merged: dict[str, Param] = {}
    for path in sorted(DEFAULTS_DIR.glob("*.toml")):
        new = _shipped(path)
        if twice := merged.keys() & new.keys():
            raise ConfigError(f"{path.name} repeats {', '.join(sorted(twice))}")
        merged |= new
    return ParameterSet(merged)


def load_parameters(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> ParameterSet:
    """Return the shipped parameters, changed by a user file and then by ``overrides``.

    A name that is not in the shipped files is an error, because it is nearly always a typing mistake.
    """
    params = default_parameters()
    if path is not None:
        changed = {p.key: p for p in params.params()}
        for section, entries in read_toml(path).items():
            for name, raw in entries.items():
                table = raw if isinstance(raw, dict) else {"value": raw}
                if "value" not in table or not set(table) <= _FIELDS:
                    raise ConfigError(f"{path}: {section}.{name} needs a value, and optionally a unit and a source")
                changed[f"{section}.{name}"] = _changed(params.param(f"{section}.{name}"), table, f"set in {Path(path).name}")
        params = ParameterSet(changed)
    return params.with_overrides(overrides) if overrides else params


__all__ = [
    "TBD",
    "Param",
    "ParameterSet",
    "Status",
    "default_parameters",
    "load_parameters",
    "read_toml",
]
