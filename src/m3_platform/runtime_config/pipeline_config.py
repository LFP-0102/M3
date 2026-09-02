"""Top-level pipeline config: the whole M3 run as one pydantic object.

Mirrors the shape of ``repro/configs/small_repro.json`` exactly so the config
values round-trip unchanged.
"""

from __future__ import annotations

from typing import Optional

from pydantic import Field, field_validator, model_validator

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.evaluate_config import EvaluateConfig
from m3_platform.runtime_config.data_config import DataConfig
from m3_platform.runtime_config.distributed_config import DistributedConfig
from m3_platform.runtime_config.prepare_config import PrepareConfig
from m3_platform.runtime_config.splits_config import SplitsConfig
from m3_platform.runtime_config.tokenize_config import TokenizeConfig
from m3_platform.runtime_config.train_config import TrainConfig
from m3_platform.runtime_config.data_config import expand_env_value


class M3Config(BaseConfig):
    output_root: str = Field(
        default="repro/outputs/run",
        description="输出根目录(相对路径基于仓库根)",
        json_schema_extra={"yaml_comment": "输出根目录(相对=仓库根)"},
    )
    prepare: Optional[PrepareConfig] = Field(default=None, description="prepare 阶段配置")
    tokenize: Optional[TokenizeConfig] = Field(default=None, description="tokenize 阶段配置(流式训练需要)")
    splits: SplitsConfig = Field(default_factory=SplitsConfig, description="train/val/test 日划分")
    train: Optional[TrainConfig] = Field(default=None, description="train 阶段配置")
    evaluate: Optional[EvaluateConfig] = Field(default=None, description="evaluate 阶段配置")
    data: Optional[DataConfig] = Field(default=None, description="完整数据集配置")
    distributed: DistributedConfig = Field(default_factory=DistributedConfig, description="分布式运行配置")

    @field_validator("output_root", mode="before")
    @classmethod
    def _expand_output_root(cls, value: str) -> str:
        return expand_env_value(value)

    @model_validator(mode="after")
    def _validate_full_config(self) -> "M3Config":
        if self.data is not None and "strategy" not in self.splits.model_fields_set:
            raise ValueError("full configuration must explicitly set splits.strategy (time or random)")
        return self

    def section(self, stage: str) -> Optional[BaseConfig]:
        return getattr(self, stage, None)
