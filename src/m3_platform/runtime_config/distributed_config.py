"""Distributed execution and output policy configuration."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, AliasChoices

from m3_platform.runtime_config.base_config import BaseConfig


class DistributedConfig(BaseConfig):
    backend: Literal["auto", "nccl", "gloo"] = "auto"
    expected_world_size: Optional[int] = Field(default=None, ge=1)
    allow_world_size_change: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_world_size_change", "resume_compatibility"),
    )
    output_policy: Literal["rank0", "shared", "per_rank"] = "rank0"

