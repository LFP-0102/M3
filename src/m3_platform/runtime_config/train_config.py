"""Train stage config (VQ tokenizer + LOB-conditioned AR model).

Defaults replicate ``repro/run_all.py:run_train`` exactly: the streaming path
(batch=96/lr=2e-4) and the in-memory path (batch=8/lr=3e-4) are two distinct
per-branch defaults, resolved by mode in ``model_validator``.  The explicit
values in a config file always win.
"""

from __future__ import annotations

from typing import Optional

from pydantic import Field, field_validator, model_validator

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.data_config import expand_env_value

MODEL_SIZES = ("tiny", "small", "base", "large", "xlarge")
LR_SCHEDULES = ("constant", "cosine")
MIXED_PRECISIONS = ("none", "bf16")


class TrainConfig(BaseConfig):
    tokenizer_checkpoint: Optional[str] = Field(
        default=None,
        description="已训练 tokenizer 路径(None=现场训练一个)",
        json_schema_extra={"yaml_comment": "tokenizer checkpoint(None=现场训练)"},
    )
    released_ar_checkpoint: Optional[str] = Field(
        default=None,
        description="作者 released AR checkpoint(released_baseline 模式)",
        json_schema_extra={"yaml_comment": "released AR checkpoint(baseline 模式)"},
    )
    tokenized_root: Optional[str] = Field(
        default=None,
        description="预 tokenize 窗口根目录(流式路径; 与 train_shards 互斥)",
        json_schema_extra={"yaml_comment": "预 tokenize 窗口根目录(流式训练)"},
    )
    val_tokenized_root: Optional[str] = Field(
        default=None,
        description="流式验证集窗口根目录(可选)",
        json_schema_extra={"yaml_comment": "流式验证窗口根目录(可选)"},
    )
    model_size: str = Field(default="tiny", json_schema_extra={"yaml_comment": "模型尺寸: tiny/small/base/large/xlarge"})
    window_size: int = Field(default=1024, ge=1, json_schema_extra={"yaml_comment": "窗口长度"})
    stride: int = Field(default=256, ge=1, json_schema_extra={"yaml_comment": "窗口步长(内存路径)"})
    batch_size: Optional[int] = Field(
        default=None, ge=1,
        description="batch 大小; None 时按模式取默认(流式 96 / 内存 8)",
        json_schema_extra={"yaml_comment": "batch(None=按模式默认)"},
    )
    tokenizer_steps: int = Field(default=1500, ge=0, json_schema_extra={"yaml_comment": "tokenizer 优化步数"})
    tokenizer_batch_size: int = Field(default=8, ge=1, json_schema_extra={"yaml_comment": "tokenizer batch"})
    tokenizer_epochs: int = Field(default=1, ge=1, json_schema_extra={"yaml_comment": "tokenizer 遍历轮数"})
    ar_steps: int = Field(default=300, ge=0, json_schema_extra={"yaml_comment": "AR 优化步数"})
    ar_epochs: int = Field(default=1, ge=1, json_schema_extra={"yaml_comment": "AR 遍历轮数"})
    lr: Optional[float] = Field(
        default=None, gt=0,
        description="学习率; None 时按模式取默认(流式 2e-4 / 内存 3e-4)",
        json_schema_extra={"yaml_comment": "学习率(None=按模式默认)"},
    )
    weight_decay: float = Field(default=0.01, ge=0, json_schema_extra={"yaml_comment": "权重衰减"})
    grad_accum_steps: int = Field(default=1, ge=1, json_schema_extra={"yaml_comment": "梯度累积步数"})
    warmup_steps: int = Field(default=0, ge=0, json_schema_extra={"yaml_comment": "预热步数"})
    lr_schedule: str = Field(default="constant", json_schema_extra={"yaml_comment": "学习率调度: constant/cosine"})
    mixed_precision: str = Field(default="none", json_schema_extra={"yaml_comment": "混合精度: none/bf16"})
    save_every: Optional[int] = Field(default=None, ge=1, json_schema_extra={"yaml_comment": "checkpoint 间隔(None=每步)"})
    eval_every: Optional[int] = Field(default=None, ge=1, json_schema_extra={"yaml_comment": "验证间隔(None=每步)"})
    gradient_checkpointing: bool = Field(default=False, json_schema_extra={"yaml_comment": "是否梯度检查点"})
    shuffle_seed: int = Field(default=0, ge=0, json_schema_extra={"yaml_comment": "流式 shuffle 种子(0=文件序)"})
    resume_path: Optional[str] = Field(default=None, json_schema_extra={"yaml_comment": "resume checkpoint"})
    num_gpus: int = Field(default=1, ge=1, json_schema_extra={"yaml_comment": "GPU 数(torchrun 时自动)"})
    seed: int = Field(default=2026, ge=0, json_schema_extra={"yaml_comment": "随机种子"})

    @field_validator("tokenizer_checkpoint", "released_ar_checkpoint", "tokenized_root", "val_tokenized_root", "resume_path", mode="before")
    @classmethod
    def _expand_paths(cls, value: str | None) -> str | None:
        return None if value is None else expand_env_value(value)

    @field_validator("model_size")
    @classmethod
    def _validate_model_size(cls, v: str) -> str:
        if v not in MODEL_SIZES:
            raise ValueError(f"model_size 必须是 {MODEL_SIZES} 之一, 当前值: {v!r}")
        return v

    @field_validator("lr_schedule")
    @classmethod
    def _validate_lr_schedule(cls, v: str) -> str:
        if v not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule 必须是 {LR_SCHEDULES} 之一, 当前值: {v!r}")
        return v

    @field_validator("mixed_precision")
    @classmethod
    def _validate_mixed_precision(cls, v: str) -> str:
        if v not in MIXED_PRECISIONS:
            raise ValueError(f"mixed_precision 必须是 {MIXED_PRECISIONS} 之一, 当前值: {v!r}")
        return v

    @model_validator(mode="after")
    def _resolve_per_mode_defaults(self) -> "TrainConfig":
        """复刻 run_all 的 per-branch 默认: 流式 batch=96/lr=2e-4, 内存 batch=8/lr=3e-4."""
        streaming = self.tokenized_root is not None
        if self.batch_size is None:
            self.batch_size = 96 if streaming else 8
        if self.lr is None:
            self.lr = 2e-4 if streaming else 3e-4
        return self
