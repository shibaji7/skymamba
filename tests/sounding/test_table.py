# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Tables and the files they are written to."""

import csv

import numpy as np
import pytest

from skymamba.errors import AccuracyWarning, ConfigError, DataError, InputError
from skymamba.parameters import default_parameters
from skymamba.sounding import Table, read_table
from skymamba.sounding._common import positive, warn_once
from skymamba.sounding.table import make_table

UNITS = {"freq_hz": "Hz", "layer": "", "hops": "1", "loss_db": "dB"}
ROWS = [(1e7 / 3, "Es", 1, np.nan), (5e6, 'F, "high"', 2, 0.1 + 0.2)]


def test_a_file_reads_back_exactly(tmp_path):
    t = make_table("test", UNITS, ROWS, {"lat_deg": 40.0, "hops": [1, 2], "name": 'a "b"\nc', "none": None})
    f = tmp_path / "t.csv"
    t.write_csv(f)
    back = read_table(f)
    assert (back.kind, dict(back.units), dict(back.meta)) == (t.kind, UNITS, dict(t.meta))
    for name in UNITS:
        np.testing.assert_array_equal(back[name], t[name])
        assert back[name].dtype.kind == t[name].dtype.kind
    text = f.read_text()
    assert '# column ["freq_hz", "Hz", "float"]' in text and '# setting ["lat_deg", 40.0]' in text
    rows = list(csv.reader(line for line in text.splitlines() if not line.startswith("#")))
    assert rows[0] == list(UNITS) and float(rows[1][0]) == ROWS[0][0]


def test_an_empty_table_reads_back(tmp_path):
    f = tmp_path / "t.csv"
    make_table("test", UNITS, [], {}).write_csv(f)
    back = read_table(f)
    assert len(back) == 0 and list(back.columns) == list(UNITS) and back["hops"].dtype.kind == "i"


def test_damaged_files(tmp_path):
    f = tmp_path / "t.csv"
    with pytest.raises(DataError, match="cannot read"):
        read_table(f)
    f.write_text("a,b\n1,2\n")
    with pytest.raises(DataError, match="not a table"):
        read_table(f)
    make_table("test", UNITS, ROWS, {}).write_csv(f)
    f.write_text(f.read_text() + "1.0,F\n")
    with pytest.raises(DataError, match="damaged"):
        read_table(f)
    f.write_text("")
    with pytest.raises(DataError, match="not a table"):
        read_table(f)


def test_columns():
    t = make_table("test", UNITS, ROWS, {})
    assert t.where(layer="Es", hops=1)["freq_hz"].tolist() == [1e7 / 3] and len(t.where(hops=3)) == 0
    with pytest.raises(InputError, match="no column 'x'"):
        t["x"]
    with pytest.raises(InputError, match="unit"):
        Table("test", {"a": np.zeros(1)}, {})
    with pytest.raises(InputError, match="equally long"):
        Table("test", {"a": np.zeros(1), "b": np.zeros(2)}, {"a": "1", "b": "1"})


def test_repeated_warnings_come_once():
    import warnings

    def noisy():
        with warn_once(stacklevel=3):
            for k in range(3):
                warnings.warn(f"number {k}", AccuracyWarning, stacklevel=1)

    with pytest.warns(AccuracyWarning) as caught:
        noisy()
    assert [str(w.message) for w in caught] == ["number 0 (first of 3 such warnings)"]


def test_settings_must_be_positive():
    with pytest.raises(ConfigError, match="muf"):
        positive(default_parameters().with_overrides({"muf.rel_tol": -1.0}), "muf.rel_tol")
