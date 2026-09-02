"""Converter registry: maps a source format name to its prepare entry point.

Adapted from the XJTU ``@check`` registry pattern: modules self-register via
``@converter(name)`` and auto-discovery happens lazily on first lookup, so a new
vendor converter is picked up without touching any dispatch code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from m3_platform.common.registry_utils import import_submodules

#: A converter is the module's verbatim ``main(argv)`` entry point.
ConverterFunc = Callable[..., None]


@dataclass(frozen=True)
class ConverterEntry:
    name: str
    func: ConverterFunc


_REGISTRY: dict[str, ConverterEntry] = {}


def converter(name: str) -> Callable[[ConverterFunc], ConverterFunc]:
    def _register(func: ConverterFunc) -> ConverterFunc:
        if name in _REGISTRY:
            raise ValueError(f"converter {name!r} already registered: {_REGISTRY[name].func}")
        _REGISTRY[name] = ConverterEntry(name=name, func=func)
        return func

    return _register


def _ensure_loaded() -> None:
    from m3_platform.data_pipeline import convert as convert_package

    import_submodules(convert_package)


def get_converter(name: str) -> ConverterEntry:
    if name not in _REGISTRY:
        _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"no converter registered for format {name!r}; known: {converter_names()}")
    return _REGISTRY[name]


def converter_names() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY)
