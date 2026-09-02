"""Split strategy registry (same lazy-registration pattern as convert/checks)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SplitStrategy = Callable[[Path, list[str]], list[str]]


@dataclass(frozen=True)
class SplitEntry:
    name: str
    func: SplitStrategy


_REGISTRY: dict[str, SplitEntry] = {}


def split_strategy(name: str) -> Callable[[SplitStrategy], SplitStrategy]:
    def _register(func: SplitStrategy) -> SplitStrategy:
        if name in _REGISTRY:
            raise ValueError(f"split strategy {name!r} already registered: {_REGISTRY[name].func}")
        _REGISTRY[name] = SplitEntry(name=name, func=func)
        return func

    return _register


def get_split_strategy(name: str) -> SplitEntry:
    if name not in _REGISTRY:
        raise KeyError(f"no split strategy registered for {name!r}; known: {split_strategy_names()}")
    return _REGISTRY[name]


def split_strategy_names() -> list[str]:
    return sorted(_REGISTRY)
