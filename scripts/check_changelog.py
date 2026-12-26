#!/usr/bin/env python
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Pre-commit hook: a commit that changes the package (``src/skymamba/``) must also change CHANGELOG.md or a file in changes/, and
CHANGELOG.md must keep an "Unreleased" section. Work on a parallel branch writes ``changes/<branch>.md``, which is moved into CHANGELOG.md at the merge.

Bypass for a commit with no user-visible change: ``SKIP=changelog git commit ...``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def staged() -> list[str]:
    """Paths staged for the next commit."""
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    return [x for x in out.splitlines() if x]


def main() -> int:
    """Check the changelog against the staged files; returns the exit status."""
    if "## [Unreleased]" not in (ROOT / "CHANGELOG.md").read_text():
        print("CHANGELOG.md must keep a '## [Unreleased]' section")
        return 1
    files = staged()
    noted = any(f == "CHANGELOG.md" or f.startswith("changes/") for f in files)
    if any(f.startswith("src/skymamba/") for f in files) and not noted:
        print(
            "src/skymamba/ changed: add a line under '## [Unreleased]' in CHANGELOG.md, or in changes/<branch>.md (or SKIP=changelog)"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
