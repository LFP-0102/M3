"""Temporal split config: which trading days belong to train/val/test."""

from __future__ import annotations

from typing import List, Literal

from pydantic import Field

from m3_platform.runtime_config.base_config import BaseConfig


class SplitsConfig(BaseConfig):
    # ``time`` preserves the historical small_repro behavior.  Full configs
    # must explicitly include this key; M3Config checks model_fields_set.
    strategy: Literal["time", "random"] = Field(default="time", json_schema_extra={"yaml_comment": "切分策略: time/random（完整配置必须显式填写）"})
    train: List[str] = Field(default_factory=list, json_schema_extra={"yaml_comment": "训练日列表"})
    val: List[str] = Field(default_factory=list, json_schema_extra={"yaml_comment": "验证日列表"})
    test: List[str] = Field(default_factory=list, json_schema_extra={"yaml_comment": "测试日列表"})


# Public singular alias used by the full-data configuration contract.
SplitConfig = SplitsConfig
