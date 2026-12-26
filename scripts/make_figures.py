#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Run the examples and store what the documentation shows of them: the figure and the printed text.

python scripts/make_figures.py [name ...]     all examples, or those named

Figures go to docs/_static/figures/, text to docs/examples/output/. A committed picture must be under 250 kB: lower the
dpi in the example if one is not. An example may also write NAME.gif or NAME.html, which are stored next to the figure. tests/test_examples.py compares the stored text with a new run.
"""

from __future__ import annotations

import contextlib
import io
import os
import runpy
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES, TEXTS = ROOT / "docs" / "_static" / "figures", ROOT / "docs" / "examples" / "output"
MAX_BYTES = 250_000
MAX_MOVING_BYTES = 1_500_000  # a film or a scene to turn


def store_figure(source: Path, target: Path) -> int:
    """Save with 64 levels of red, green and blue, which nobody sees and which compress better; returns the size in bytes."""
    picture = Image.open(source).convert("RGB")
    picture.point(lambda v: round(round(v * 63 / 255) * 255 / 63)).save(target, optimize=True)
    return target.stat().st_size


def main(names: list[str]) -> int:
    """Run the examples; returns the exit status."""
    sys.path.insert(0, str(ROOT / "src"))
    FIGURES.mkdir(parents=True, exist_ok=True)
    TEXTS.mkdir(parents=True, exist_ok=True)
    too_large = 0
    for script in sorted((ROOT / "examples").glob("*.py")):
        if names and script.stem not in names:
            continue
        start, text = time.perf_counter(), io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(text):
                runpy.run_path(str(script))["main"](folder)
            size = store_figure(Path(folder) / f"{script.stem}.png", FIGURES / f"{script.stem}.png")
            for moving in (Path(folder) / f"{script.stem}{suffix}" for suffix in (".gif", ".html")):
                if moving.exists():
                    shutil.copy(moving, FIGURES / moving.name)
                    too_large += moving.stat().st_size > MAX_MOVING_BYTES
        (TEXTS / f"{script.stem}.txt").write_text(text.getvalue())
        too_large += size > MAX_BYTES
        print(f"{script.stem:30s}{time.perf_counter() - start:6.1f} s{size / 1000:7.0f} kB")
    return 1 if too_large else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
