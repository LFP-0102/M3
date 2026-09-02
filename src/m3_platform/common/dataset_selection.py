"""Resolve a user-facing dataset name to a repository/external data folder."""

from __future__ import annotations

import re
from pathlib import Path

_DAY = re.compile(r"^\d{8}$")
_CODE = re.compile(r"^\d{6}\.[A-Za-z]{2}$")


def resolve_dataset_root(dataset_name: str, *, data_root: str | Path) -> Path:
    """Return ``data_root/dataset_name`` and reject path traversal."""
    name = str(dataset_name).strip()
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"invalid dataset name: {dataset_name!r}; dataset name must be one path component")
    root = Path(data_root).expanduser().resolve()
    target = (root / name).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"dataset name escapes data root: {dataset_name!r}") from exc
    if not target.is_dir():
        raise FileNotFoundError(f"dataset not found: {target}")
    return target


def discover_days_and_codes(dataset_root: str | Path, *, dataset_name: str | None = None) -> tuple[list[str], list[str]]:
    """Discover date partitions and stock folders in common raw layouts.

    Supported layouts are ``dataset/day/day/code`` (legacy), ``dataset/day/code``
    and a single-day dataset ``dataset/code``.
    """
    root = Path(dataset_root)
    children = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    day_dirs = [p for p in children if _DAY.fullmatch(p.name)]
    if day_dirs:
        days = [p.name for p in day_dirs]
        codes: set[str] = set()
        for day_dir in day_dirs:
            nested = day_dir / day_dir.name
            code_dirs = nested if nested.is_dir() else day_dir
            codes.update(p.name for p in code_dirs.iterdir() if p.is_dir() and _CODE.fullmatch(p.name))
        return days, sorted(codes)
    codes = sorted(p.name for p in children if _CODE.fullmatch(p.name))
    if codes:
        inferred = dataset_name if dataset_name and _DAY.fullmatch(dataset_name) else root.name
        days = [inferred] if _DAY.fullmatch(inferred) else []
        return days, codes
    return [], []
