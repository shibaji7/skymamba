# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Use of the user's own copy of PHaRLAP.

skymamba neither contains nor downloads PHaRLAP. Its authors, the Australian Defence Science and Technology Group, distribute it at
`PHARLAP_URL`. Download it there, unpack it, and pass the folder to `find_pharlap` or set ``SKYMAMBA_PHARLAP_DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import PharlapError

PHARLAP_URL = "https://www.dst.defence.gov.au/node/1870"
"""Official page of PHaRLAP."""

ENV_VAR = "SKYMAMBA_PHARLAP_DIR"


def find_pharlap(path: str | Path | None = None, version: str | None = None) -> Path:
    """Return the folder of the user's PHaRLAP copy.

    Parameters
    ----------
    path
        A ``pharlap_<version>`` folder, or a folder that holds one or more of them. Default: the variable ``SKYMAMBA_PHARLAP_DIR``.
    version
        For example ``"4.5.3"``. Default: the only copy found, or the newest.

    Raises
    ------
    PharlapError
        If there is no copy; the message says where to download it and how to name the folder.
    """
    given = path if path is not None else os.environ.get(ENV_VAR)
    if given:
        root = Path(given).expanduser()
        candidates = [root] if root.name.startswith("pharlap_") else list(root.glob("pharlap_[0-9]*"))
        found = {c.name.removeprefix("pharlap_"): c for c in candidates if c.is_dir()}
        if version is None and found:
            return found[max(found, key=_version_key)]
        if version in found:
            return found[str(version)]
        looked = f"No PHaRLAP {version or 'copy'} in {root}" + (f" (found: {', '.join(sorted(found))})." if found else ".")
    else:
        looked = "PHaRLAP is needed here, and no folder was given."
    raise PharlapError(
        f"{looked} skymamba does not include it. Download it from {PHARLAP_URL}, unpack it, then pass the folder that holds "
        f'pharlap_<version>, for example find_pharlap("/path/to/folder"), or set {ENV_VAR}.'
    )


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split(".") if p.isdigit())


__all__ = ["ENV_VAR", "PHARLAP_URL", "find_pharlap"]
