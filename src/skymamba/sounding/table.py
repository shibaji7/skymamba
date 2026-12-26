# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Tables of results, and how they are written and read.

A file is plain CSV after a header of lines that start with ``#``. The header holds the kind of table, the settings as one line of JSON
each, and the unit and type of every column, so that a file explains itself and reads back exactly.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..errors import DataError, InputError

_FIRST = "# skymamba.sounding table, version 1"
_TYPES: dict[str, type] = {"float": float, "int": int, "str": str}


def _type_name(column: npt.NDArray[Any]) -> str:
    return {"f": "float", "i": "int"}.get(column.dtype.kind, "str")


@dataclass(frozen=True)
class Table:
    """Columns of equal length with their units. ``table["freq_hz"]`` is a column, ``len(table)`` the number of rows."""

    kind: str
    """What the rows are, for example ``"oblique ionogram"``."""
    columns: Mapping[str, npt.NDArray[Any]]
    """Numbers or strings; NaN for a number that is not known."""
    units: Mapping[str, str]
    """Unit of each column; ``"1"`` for a number without a unit, empty for text."""
    meta: Mapping[str, Any] = field(default_factory=dict)
    """Inputs and settings, for the record."""

    def __post_init__(self) -> None:
        if set(self.columns) != set(self.units):
            raise InputError("a table needs one unit for each column")
        if len({np.shape(c) for c in self.columns.values()}) > 1 or any(np.ndim(c) != 1 for c in self.columns.values()):
            raise InputError("the columns of a table must be one-dimensional and equally long")

    def __len__(self) -> int:
        return next((len(c) for c in self.columns.values()), 0)

    def __getitem__(self, name: str) -> npt.NDArray[Any]:
        try:
            return self.columns[name]
        except KeyError as e:
            raise InputError(f"no column {name!r}; there are {', '.join(self.columns)}") from e

    def where(self, **values: Any) -> Table:
        """Rows in which each named column has the given value, for example ``where(layer="Es", hops=1)``."""
        keep = np.ones(len(self), dtype=np.bool_)
        for name, value in values.items():
            keep &= self[name] == value
        return Table(self.kind, {k: v[keep] for k, v in self.columns.items()}, self.units, self.meta)

    def write_csv(self, path: str | Path) -> None:
        """Write the table with its header."""
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            f.write(f"{_FIRST}\n# kind: {json.dumps(self.kind)}\n")
            f.writelines(f"# setting {json.dumps([k, v], default=str)}\n" for k, v in self.meta.items())
            f.writelines(f"# column {json.dumps([k, self.units[k], _type_name(v)])}\n" for k, v in self.columns.items())
            out = csv.writer(f, lineterminator="\n")
            out.writerow(self.columns)
            out.writerows(zip(*(c.tolist() for c in self.columns.values()), strict=True))


def make_table(kind: str, units: Mapping[str, str], rows: Sequence[Sequence[Any]], meta: Mapping[str, Any]) -> Table:
    """Table from rows in the order of ``units``. Columns without a unit are text, ``hops`` is a whole number, the rest are floats."""
    columns: dict[str, npt.NDArray[Any]] = {}
    for i, (name, unit) in enumerate(units.items()):
        kind_of = str if not unit else (np.int64 if name == "hops" else np.float64)
        columns[name] = np.array([row[i] for row in rows], dtype=kind_of)
    return Table(kind, columns, units, meta)


def read_table(path: str | Path) -> Table:
    """Read a file written by `Table.write_csv`."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise DataError(f"cannot read {path}: {e}") from e
    n = next((i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))
    if not lines or lines[0] != _FIRST:
        raise DataError(f"{path} is not a table of skymamba.sounding: its first line should be {_FIRST!r}")
    try:
        kind = json.loads(lines[1].removeprefix("# kind: "))
        meta = dict(json.loads(line.removeprefix("# setting ")) for line in lines[2:n] if line.startswith("# setting "))
        about = [json.loads(line.removeprefix("# column ")) for line in lines[2:n] if line.startswith("# column ")]
        names, *rows = list(csv.reader(lines[n:]))
        if names != [name for name, _, _ in about] or any(len(r) != len(names) for r in rows):
            raise ValueError("the columns do not agree with the header")
        columns = {name: np.asarray([_TYPES[t](r[i]) for r in rows], dtype=_TYPES[t]) for i, (name, _, t) in enumerate(about)}
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise DataError(f"{path} is damaged: {e}") from e
    return Table(kind, columns, {name: unit for name, unit, _ in about}, meta)


__all__ = ["Table", "make_table", "read_table"]
