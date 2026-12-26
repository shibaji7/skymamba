# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""A warning of the package fails a test unless the test expects it."""

import warnings

import pytest


@pytest.fixture(autouse=True)
def _package_warnings_are_errors():
    from skymamba.errors import PropagationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", PropagationWarning)
        yield
