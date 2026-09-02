"""Config merger: config file + CLI overrides -> validated pydantic config.

Override semantics match XJTU's ``_collect_cli_overrides``: only non-None
values override, and only known fields are accepted (typo'd keys are rejected
by pydantic's ``extra="forbid"`` when the section is rebuilt).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.evaluate_config import EvaluateConfig
from m3_platform.runtime_config.loaders import load_raw
from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.prepare_config import PrepareConfig
from m3_platform.runtime_config.splits_config import SplitsConfig
from m3_platform.runtime_config.tokenize_config import TokenizeConfig
from m3_platform.runtime_config.train_config import TrainConfig

_SECTION_CLASSES: Dict[str, type[BaseConfig]] = {
    "prepare": PrepareConfig,
    "tokenize": TokenizeConfig,
    "train": TrainConfig,
    "splits": SplitsConfig,
    "evaluate": EvaluateConfig,
}


class Merger:
    """Tracks applied overrides and rebuilds config sections on demand."""

    def __init__(self, config: M3Config) -> None:
        self.config = config
        self.applied: Dict[str, Any] = {}

    def apply_overrides(self, section: Optional[str], overrides: Dict[str, Any]) -> "Merger":
        """Apply CLI overrides to a section (None = top-level fields)."""
        if section is None:
            top_level: Dict[str, Any] = {}
            for key, value in overrides.items():
                if value is None or key not in M3Config.model_fields:
                    continue
                top_level[key] = value
            self.config = self.config.model_copy(update=top_level)
        else:
            if section not in _SECTION_CLASSES:
                raise KeyError(f"未知配置段: {section!r}")
            cls = _SECTION_CLASSES[section]
            base = getattr(self.config, section)
            values: Dict[str, Any] = dict(base.model_dump()) if base is not None else {}
            for key, value in overrides.items():
                if value is None or key not in cls.model_fields:
                    continue
                values[key] = value
            rebuilt = cls(**values)
            self.config = self.config.model_copy(update={section: rebuilt})
        for key, value in overrides.items():
            if value is not None:
                self.applied[key] = value
        return self

    @property
    def override_summary(self) -> Dict[str, Any]:
        return dict(self.applied)


def build_config(
    config_path: str | Path | None,
    cli_args: Optional[Dict[str, Any]] = None,
) -> tuple[M3Config, Merger]:
    """Load pipeline config from file (or defaults) and apply CLI overrides."""
    raw = load_raw(config_path) if config_path is not None else {}
    config = M3Config(**raw)
    merger = Merger(config)
    if cli_args:
        merger.apply_overrides(None, cli_args)
    return merger.config, merger
