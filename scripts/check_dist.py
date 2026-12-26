#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Check what is inside the built distributions: the wheel is the package and its licence files only, and nothing from PHaRLAP is anywhere."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCES = ("LICENSE", "COPYING", "NOTICE.md")
FORBIDDEN = ("pharlap_lib", "__pycache__", ".pyc", "docs/_build", "/.git/")


def wheel_problems(names: list[str]) -> list[str]:
    """What is missing from, or does not belong in, the wheel."""
    package = {
        p.relative_to(ROOT / "src").as_posix()
        for p in (ROOT / "src" / "skymamba").rglob("*")
        if p.suffix in {".py", ".toml", ".shc", ".npz"}
    } | {"skymamba/py.typed"}
    out = [f"wheel is missing {n}" for n in sorted(package - set(names))]
    out += [f"wheel is missing {n}" for n in LICENCES if not any(x.endswith(f".dist-info/licenses/{n}") for x in names)]
    out += [f"wheel contains {n}" for n in names if not n.startswith(("skymamba/", "skymamba-"))]
    return out


def sdist_problems(names: list[str]) -> list[str]:
    """What is missing from the source archive."""
    rel = {n.split("/", 1)[1] for n in names if "/" in n}
    needs = {
        *LICENCES,
        "README.md",
        "CHANGELOG.md",
        "ROADMAP.md",
        "CITATION.cff",
        "pyproject.toml",
        "tests/physics/closed_forms.py",
    }
    return [f"sdist is missing {n}" for n in sorted(needs - rel)]


def main(argv: list[str]) -> int:
    """Check the files in ``dist/`` (or those given); returns the exit status."""
    paths = [Path(a) for a in argv] or sorted((ROOT / "dist").glob("*"))
    bad: list[str] = []
    seen = 0
    for p in paths:
        if p.suffix == ".whl":
            names = zipfile.ZipFile(p).namelist()
            bad += wheel_problems(names)
        elif p.name.endswith(".tar.gz"):
            with tarfile.open(p) as tf:
                names = tf.getnames()
            bad += sdist_problems(names)
        else:
            continue
        bad += [f"{p.name} contains {n}" for n in names if any(f in n for f in FORBIDDEN)]
        seen += 1
    if not seen:
        print("check_dist: nothing in dist/: run `make build` first", file=sys.stderr)
        return 2
    print("\n".join(f"check_dist: {b}" for b in bad) or f"check_dist: {seen} distributions are as they should be")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
