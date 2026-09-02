"""Tokenizer stage config (prepared shards -> pre-tokenized window files).

Optional section: only present when streaming training is desired.
Fields mirror exactly what ``repro/run_all.py:run_tokenize`` reads.
"""

from __future__ import annotations

from pydantic import Field

from m3_platform.runtime_config.base_config import BaseConfig


class TokenizeConfig(BaseConfig):
    tokenizer_checkpoint: str = Field(
        description="tokenizer checkpoint (released base 或本地训练)",
        json_schema_extra={"yaml_comment": "tokenizer checkpoint 路径"},
    )
    window_size: int = Field(default=1024, ge=1, json_schema_extra={"yaml_comment": "窗口长度"})
    stride: int = Field(default=256, ge=1, json_schema_extra={"yaml_comment": "窗口步长"})
    batch_size: int = Field(default=64, ge=1, json_schema_extra={"yaml_comment": "编码 batch"})
    device: str = Field(default="cuda", json_schema_extra={"yaml_comment": "编码设备(cuda/cpu)"})
