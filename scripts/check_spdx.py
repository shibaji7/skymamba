#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Every Python file starts with the SPDX licence line and the copyright line (after an optional shebang)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ["# SPDX-License-Identifier: LGPL-3.0-or-later", "# Copyright (C) 2026 Shibaji Chakraborty"]
DIRS = ("src", "tests", "examples", "scripts", "docs")


def main() -> int:
    """List the files without the header; returns the exit status."""
    files = [
        p for d in DIRS for p in (ROOT / d).rglob("*.py") if not {"_build", "build"} & set(p.parts) and "egg-info" not in str(p)
    ]
    bad = [
        p.relative_to(ROOT).as_posix()
        for p in sorted(files)
        if [x for x in p.read_text().splitlines()[:3] if not x.startswith("#!")][:2] != HEADER
    ]
    if bad:
        print("missing the SPDX header:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    print(f"check_spdx: ok ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
