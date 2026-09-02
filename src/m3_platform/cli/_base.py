"""Shared CLI helpers: config args, override collection, exit-code guard."""

from __future__ import annotations

import argparse
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from m3_platform.common.logging_utils import get_logger
from m3_platform.common.paths import CONFIG_DIR, resolve
from m3_platform.data_pipeline.orchestrator import M3Pipeline
from m3_platform.runtime_config.merger import Merger
from m3_platform.runtime_config.pipeline_config import M3Config

logger = get_logger(logger_name="m3_platform.cli")


def default_config_path() -> Optional[Path]:
    path = CONFIG_DIR / "small_repro.json"
    return path if path.exists() else None


def add_config_args(parser: argparse.ArgumentParser, *, output_root: bool = True, force: bool = False) -> None:
    parser.add_argument("--config", type=Path, default=default_config_path(),
                        help="Pipeline config (.json/.yaml); defaults to configs/small_repro.json.")
    if output_root:
        parser.add_argument("--output-root", type=Path, default=None,
                            help="Override output_root (relative paths resolve against the repo root).")
    if force:
        parser.add_argument("--force", action="store_true",
                            help="Re-run stages whose artifacts already exist.")


def add_override_args(parser: argparse.ArgumentParser, spec: List[tuple[str, str, Dict[str, Any]]]) -> None:
    """Add one CLI flag per override field: ``(dest, flag, argparse_kwargs)``."""
    for dest, flag, kwargs in spec:
        parser.add_argument(f"--{flag}", dest=dest, **kwargs)


def collect_overrides(args: argparse.Namespace, spec: List[tuple[str, str, Dict[str, Any]]]) -> Dict[str, Any]:
    """Non-None values override the config file; store_true flags only enable."""
    overrides: Dict[str, Any] = {}
    for dest, _flag, kwargs in spec:
        value = getattr(args, dest)
        if kwargs.get("action") == "store_true":
            if value:
                overrides[dest] = True
        elif value is not None:
            overrides[dest] = value
    return overrides


def load_config(config_path: Optional[Path]) -> M3Config:
    from m3_platform.runtime_config.loaders import load_raw

    if config_path is None:
        return M3Config()
    raw = load_raw(config_path)
    return M3Config(**raw)


def make_pipeline(config: M3Config, output_root: Optional[Path], *, dataset_name: str | None = None,
                  data_root: Optional[Path] = None, days: Optional[list[str]] = None,
                  codes: Optional[list[str]] = None, source_format: str | None = None) -> M3Pipeline:
    return M3Pipeline(config, output_root=output_root, dataset_name=dataset_name,
                      data_root=data_root, days=days, codes=codes, source_format=source_format)


def cli_entry(fn: Callable) -> Callable:
    """Convert a CLI main into a console-script entry (exit code 0/1)."""

    @wraps(fn)
    def wrapper(argv: Optional[List[str]] = None) -> int:
        try:
            return fn(argv) or 0
        except Exception as exc:
            logger.error("%s: %s", type(exc).__name__, exc, exc_info=True)
            return 1

    return wrapper


def build_merged_pipeline(config: M3Config, section: str, overrides: Dict[str, Any],
                          output_root: Optional[Path], *, dataset_name: str | None = None,
                          data_root: Optional[Path] = None, days: Optional[list[str]] = None,
                          codes: Optional[list[str]] = None, source_format: str | None = None) -> M3Pipeline:
    """Apply per-section CLI overrides and return a pipeline.

    ``Merger`` rebuilds the config via ``model_copy``, so the returned merger is
    the authoritative config holder.
    """
    merger = Merger(config)
    merger.apply_overrides(section, overrides)
    return M3Pipeline(merger.config, output_root=output_root, dataset_name=dataset_name,
                      data_root=data_root, days=days, codes=codes, source_format=source_format)
