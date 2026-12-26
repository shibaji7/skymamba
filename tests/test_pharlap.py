# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Finding the user's own PHaRLAP copy."""

import pytest

from skymamba import pharlap
from skymamba.errors import PharlapError


def test_without_a_copy_the_user_is_told_where_to_get_it(monkeypatch, tmp_path):
    monkeypatch.delenv(pharlap.ENV_VAR, raising=False)
    for path in (None, tmp_path, tmp_path / "missing"):
        with pytest.raises(PharlapError, match=pharlap.PHARLAP_URL):
            pharlap.find_pharlap(path)


def test_finds_the_copy(monkeypatch, tmp_path):
    for v in ("4.5.3", "4.10.0"):
        (tmp_path / f"pharlap_{v}").mkdir()
    assert pharlap.find_pharlap(tmp_path).name == "pharlap_4.10.0"
    assert pharlap.find_pharlap(tmp_path, "4.5.3").name == "pharlap_4.5.3"
    assert pharlap.find_pharlap(tmp_path / "pharlap_4.5.3").name == "pharlap_4.5.3"
    monkeypatch.setenv(pharlap.ENV_VAR, str(tmp_path))
    assert pharlap.find_pharlap(version="4.5.3").is_dir()
    with pytest.raises(PharlapError, match=r"found: 4\.10\.0, 4\.5\.3"):
        pharlap.find_pharlap(version="1.0")
