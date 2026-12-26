# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Errors and warnings of the package.

`PropagationError` catches everything raised here. Each class also inherits the matching built-in, so ``except ValueError`` keeps working.

A physical outcome is not an error: a ray that penetrates the layer or never lands says so in its status
(`skymamba.contracts.RayStatus`).
"""

from __future__ import annotations


class PropagationError(Exception):
    """Base class of every error raised by the package."""


class ConfigError(PropagationError, ValueError):
    """A setting is unknown or has a bad value."""


class InputError(PropagationError, ValueError):
    """An argument has the wrong shape, unit, order or range."""


class GridError(InputError):
    """A grid is not increasing, holds NaN, or does not cover what was asked for."""


class MissingInputError(PropagationError, ValueError):
    """Something the calculation needs was not given, for example collision rates for absorption."""


class MissingParameterError(PropagationError, KeyError):
    """A constant whose value is not established: the code refuses to guess it."""

    def __str__(self) -> str:
        """The plain message (``KeyError`` would show it quoted)."""
        return str(self.args[0]) if self.args else ""


class MissingDependencyError(PropagationError, ImportError):
    """An optional package is not installed; the message names the extra that brings it."""

    def __init__(self, package: str, extra: str) -> None:
        super().__init__(f'{package} is needed here but not installed. Try: pip install "skymamba[{extra}]"')


class DataError(PropagationError, OSError):
    """A model file is missing, unreadable, or not what it should be."""


class SolverError(PropagationError, RuntimeError):
    """A solver could not give an answer."""


class ConvergenceError(SolverError):
    """Homing or a linear solve did not converge."""


class ResolutionError(SolverError):
    """Cells or steps are too coarse for the wavelength."""


class StabilityError(SolverError):
    """The field grew without limit."""


class PharlapError(PropagationError, RuntimeError):
    """The bridge to the user's own copy of PHaRLAP failed or found no copy."""


class NotImplementedYetError(PropagationError, NotImplementedError):
    """A planned capability that exists only as a documented slot in ``skymamba.future``."""

    def __init__(self, what: str, roadmap: str = "see ROADMAP.md") -> None:
        super().__init__(f"{what} is not implemented yet ({roadmap}).")


class PropagationWarning(UserWarning):
    """Base class of every warning given by the package."""


class AccuracyWarning(PropagationWarning):
    """A result was returned, but its accuracy is doubtful."""


class ValidityWarning(PropagationWarning):
    """The inputs are outside the range where the model holds."""


class LegacyBehaviourWarning(PropagationWarning, FutureWarning):
    """An old default is in use and will change."""


__all__ = [
    "AccuracyWarning",
    "ConfigError",
    "ConvergenceError",
    "DataError",
    "GridError",
    "InputError",
    "LegacyBehaviourWarning",
    "MissingDependencyError",
    "MissingInputError",
    "MissingParameterError",
    "NotImplementedYetError",
    "PharlapError",
    "PropagationError",
    "PropagationWarning",
    "ResolutionError",
    "SolverError",
    "StabilityError",
    "ValidityWarning",
]
