"""Evaluate stage config (AR rollout vs. real continuation)."""

from __future__ import annotations

from pydantic import Field

from m3_platform.runtime_config.base_config import BaseConfig


class EvaluateConfig(BaseConfig):
    num_windows: int = Field(default=8, ge=1, json_schema_extra={"yaml_comment": "评估窗口数"})
    prompt_tokens: int = Field(default=256, ge=1, json_schema_extra={"yaml_comment": "prompt token 数"})
    gen_tokens: int = Field(default=512, ge=1, json_schema_extra={"yaml_comment": "生成 token 数"})
    temperature: float = Field(default=1.0, json_schema_extra={"yaml_comment": "采样温度"})
    seed: int = Field(default=2026, ge=0, json_schema_extra={"yaml_comment": "随机种子"})
