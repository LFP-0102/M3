"""Registry auto-discovery helper (from XJTU-ODPlatform common/registry_utils.py)."""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType


def import_submodules(package: ModuleType) -> None:
    """Import every non-private submodule of ``package`` so that modules
    self-register on import (e.g. ``@check`` / ``@converter`` decorators)."""
    for module in pkgutil.iter_modules(package.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{package.__name__}.{module.name}")
