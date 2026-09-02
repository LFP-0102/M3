"""Stage config registry: maps a stage name to its pydantic config class."""

from __future__ import annotations

from typing import Dict, Type

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.evaluate_config import EvaluateConfig
from m3_platform.runtime_config.prepare_config import PrepareConfig
from m3_platform.runtime_config.splits_config import SplitsConfig
from m3_platform.runtime_config.tokenize_config import TokenizeConfig
from m3_platform.runtime_config.train_config import TrainConfig

_STAGE_CONFIGS: Dict[str, Type[BaseConfig]] = {
    "prepare": PrepareConfig,
    "tokenize": TokenizeConfig,
    "train": TrainConfig,
    "splits": SplitsConfig,
    "evaluate": EvaluateConfig,
}


def register_stage_config(name: str, cls: Type[BaseConfig]) -> None:
    if name in _STAGE_CONFIGS:
        raise ValueError(f"配置段 {name!r} 已注册: {_STAGE_CONFIGS[name]}")
    _STAGE_CONFIGS[name] = cls


def get_stage_config(name: str) -> Type[BaseConfig]:
    if name not in _STAGE_CONFIGS:
        raise KeyError(f"配置段 {name!r} 未注册, 已注册: {sorted(_STAGE_CONFIGS)}")
    return _STAGE_CONFIGS[name]


def stage_names() -> list[str]:
    return sorted(_STAGE_CONFIGS)
