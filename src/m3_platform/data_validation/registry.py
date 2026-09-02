"""Check registry (adapted from XJTU-ODPlatform data_validation/registry.py).

Checks self-register via ``@check(name, severity)`` and are discovered lazily by
importing every ``checks.*`` submodule on first use.  Each check inspects a
:class:`CheckContext` and returns a :class:`CheckResult`; the audit service
merges each result's ``flags`` and ``details`` into the shard report.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from m3_platform.common.registry_utils import import_submodules


class CheckSeverity(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class CheckContext:
    """Everything a check may need: either a manifest-level or shard-level view.

    For shard checks the arrays are the ones loaded from the NPZ (same load the
    legacy audit did once); for the manifest check only ``manifest`` is set.
    """

    manifest: Optional[dict] = None
    shard: Optional[dict] = None
    path: Optional[Path] = None
    events: Optional[np.ndarray] = None
    lob: Optional[np.ndarray] = None
    initial_state: Optional[np.ndarray] = None
    times: Optional[np.ndarray] = None
    feature_clip: Optional[Path] = None


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    message: str = ""
    flags: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckEntry:
    name: str
    func: Callable[[CheckContext], CheckResult]
    severity: CheckSeverity


_REGISTRY: dict[str, CheckEntry] = {}


def check(name: str, severity: CheckSeverity = CheckSeverity.ERROR) -> Callable:
    def _register(func: Callable[[CheckContext], CheckResult]) -> Callable[[CheckContext], CheckResult]:
        if name in _REGISTRY:
            raise ValueError(f"check {name!r} already registered: {_REGISTRY[name].func}")
        _REGISTRY[name] = CheckEntry(name=name, func=func, severity=severity)
        return func

    return _register


def ensure_loaded() -> None:
    from m3_platform.data_validation import checks as checks_package

    import_submodules(checks_package)


def get_check(name: str) -> CheckEntry:
    ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"no check registered for {name!r}; known: {list_checks()}")
    return _REGISTRY[name]


def list_checks() -> list[str]:
    ensure_loaded()
    return sorted(_REGISTRY)
