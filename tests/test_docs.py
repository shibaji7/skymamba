# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""The code in the documentation runs.

The ``python`` blocks of a page run one after the other, in one namespace and in an empty folder. A ``toml`` block whose first line is a
comment with a file name is written to that file. A ``text`` block is what the ``python`` block before it prints.
"""

import re
from pathlib import Path

import pytest

from .ionosphere.test_model_files import ALT, gitm_file, sami_file, waccm_file
from .test_examples import same

ROOT = Path(__file__).parents[1]
BLOCK = re.compile(r"^```(python|toml|text)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
PAGES = {
    p.relative_to(ROOT).as_posix(): blocks
    for p in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    if "_build" not in p.parts and (blocks := BLOCK.findall(p.read_text()))
}
NEEDS = {"docs/user/models.md": ("PyIRI", "pymsis", "netCDF4", "xarray")}


def make_model_files(folder):
    """Small files under the names that the page on models uses."""
    sami_file(folder / "my_sami3.nc")
    gitm_file(folder / "my_gitm.nc", ALT, "km")
    waccm_file(folder / "my_waccmx.nc")


@pytest.mark.parametrize("page", PAGES)
def test_page(page, tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib").use("Agg")
    for package in NEEDS.get(page, ()):
        pytest.importorskip(package)
    from matplotlib import pyplot as plt

    monkeypatch.chdir(tmp_path)
    if page in NEEDS:
        make_model_files(tmp_path)
    names, printed = {"__name__": "docs"}, ""
    try:
        for number, (language, text) in enumerate(PAGES[page], 1):
            if language == "toml":
                (tmp_path / re.match(r"# (\S+\.toml)", text)[1]).write_text(text)
            elif language == "text":
                assert same(text, printed), f"block {number} should be\n{printed}"
            else:
                exec(compile(text, f"{page}, block {number}", "exec"), names)
                printed = capsys.readouterr().out
    finally:
        plt.close("all")


def test_pages_with_code_are_found():
    assert {"README.md", "docs/user/quickstart.md", "docs/user/parameters.md"} <= set(PAGES)
