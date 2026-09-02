"""Exceptions raised by dataset preparation adapters."""

from __future__ import annotations


class PreparationError(RuntimeError):
    """A required dataset partition could not be prepared safely."""

