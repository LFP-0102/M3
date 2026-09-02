"""Strict external dataset configuration for full-data runs."""

from __future__ import annotations

import os
import re
from typing import Literal

from pydantic import Field, field_validator

from m3_platform.runtime_config.base_config import BaseConfig

_UNRESOLVED_ENV = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")


def expand_env_path(value: str) -> Path:
    """Expand environment variables and ``~`` in an external path.

    Unset variables are rejected instead of silently producing a wrong path.
    """
    from pathlib import Path

    expanded = expand_env_value(value)
    return Path(expanded)


def expand_env_value(value: str) -> str:
    """Expand a path-like string while preserving its separator spelling."""
    expanded = os.path.expanduser(os.path.expandvars(str(value)))
    if _UNRESOLVED_ENV.search(expanded):
        raise ValueError(f"environment variable is not set in path: {value!r}")
    return expanded


class DataConfig(BaseConfig):
    dataset_root: str = Field(..., description="Canonical Parquet dataset root")
    manifest: str = Field(default="manifest.json", description="Dataset manifest path")
    source_format: Literal["parquet", "wind_csv"] = "parquet"
    event_mode: Literal["strict_events", "proxy_events"]

    @field_validator("dataset_root", "manifest", mode="before")
    @classmethod
    def _expand_paths(cls, value: str) -> str:
        return expand_env_value(value)
