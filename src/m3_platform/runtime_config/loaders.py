"""Config file loaders: .json and .yaml are parsed by file extension."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml


def load_raw(config_path: str | Path) -> Dict[str, Any]:
    """Parse a config file into a plain dict (json or yaml by extension)."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    suffix = path.suffix.lower()
    if suffix in (".json",):
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    raise ValueError(f"不支持的配置文件扩展名: {suffix!r} (支持 .json/.yaml/.yml)")
