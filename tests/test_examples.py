# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Every script in examples/ runs without a warning of the package, and prints the numbers that the documentation shows."""

import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))
NEEDS = {
    "model_ionosphere": ("PyIRI", "pymsis"),
    "rays_over_the_earth": ("plotly",),
}
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def same(stored: str, new: str) -> bool:
    """The words are equal, and the numbers up to one unit of the last printed digit: another computer may round the other way."""
    if NUMBER.sub("#", stored).split() != NUMBER.sub("#", new).split():
        return False
    pairs = zip(NUMBER.findall(stored), NUMBER.findall(new), strict=True)
    return all(abs(float(a) - float(b)) < 1.5 * 10.0 ** -len(a.partition(".")[2]) for a, b in pairs)


def test_comparison():
    assert same("a 1.25 dB", "a 1.26 dB") and not same("a 1.25 dB", "a 1.27 dB") and not same("a 1.25 dB", "b 1.25 dB")


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example(script, tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib").use("Agg")
    for package in NEEDS.get(script.stem, ()):
        pytest.importorskip(package)
    from matplotlib import pyplot as plt

    monkeypatch.chdir(tmp_path)
    try:
        runpy.run_path(str(script))["main"](tmp_path)
    finally:
        plt.close("all")
    printed = capsys.readouterr().out
    stored = (ROOT / "docs" / "examples" / "output" / f"{script.stem}.txt").read_text()
    assert same(stored, printed), f"run `make figures`; the example now prints\n{printed}"
    assert (tmp_path / f"{script.stem}.png").stat().st_size > 0


def test_every_example_is_documented():
    pages = {p.stem for p in (ROOT / "docs" / "examples").glob("*.md")} - {"index"}
    assert pages == {p.stem for p in SCRIPTS}


def test_committed_pictures_are_small():
    stored = {
        suffix: [p for p in (ROOT / "docs").rglob(f"*.{suffix}") if "_build" not in p.parts]
        for suffix in ("png", "jpg", "pdf", "gif", "html")
    }
    still, moving = stored["png"] + stored["jpg"] + stored["pdf"], stored["gif"] + stored["html"]
    assert len(still) <= 36 and all(p.stat().st_size < 250_000 for p in still)
    assert len(moving) <= 5 and all(p.stat().st_size < 1_500_000 for p in moving)
