"""Repository-root and path resolution helpers.

Adopted from ``repro/run_all.py`` (REPO_ROOT / _resolve) as the single
source of truth for relative config paths.  Relative paths in config files
are resolved against the repository root.
"""

from __future__ import annotations

from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from ``start`` to the first ancestor whose pyproject.toml
    declares this package (``name = "m3-platform"``)."""
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for parent in [current, *current.parents]:
        marker = parent / "pyproject.toml"
        if marker.exists():
            try:
                content = marker.read_text(encoding="utf-8")
            except OSError:
                continue
            if 'name = "m3-platform"' in content:
                return parent
    return Path.cwd()


REPO_ROOT: Path = _find_repo_root(Path(__file__))

DATA_DIR: Path = REPO_ROOT / "data"
MODEL_DIR: Path = REPO_ROOT / "model"
CONFIG_DIR: Path = REPO_ROOT / "configs"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
DOCS_DIR: Path = REPO_ROOT / "docs"


def resolve(path: str | Path) -> Path:
    """Resolve a config path against the repository root (absolute paths pass through)."""
    value = Path(path)
    return value if value.is_absolute() else (REPO_ROOT / value)
