"""Prepare stage config (raw Wind CSV -> paper-encoded event shards)."""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import Field, field_validator

from m3_platform.runtime_config.base_config import BaseConfig
from m3_platform.runtime_config.data_config import expand_env_value

SESSIONS = ("am", "pm", "both")
GAP_POLICIES = ("reset", "raw")


class PrepareConfig(BaseConfig):
    source_format: str = Field(default="wind_csv", description="输入格式: wind_csv/parquet/csv/excel/jsonl")
    mapping: Optional[dict[str, Any]] = Field(default=None, description="通用表格列映射")
    dataset_root: Optional[str] = Field(default=None, description="Parquet 数据集根目录(默认使用 source_root)")
    source_root: str = Field(
        default="data/raw",
        description="原始数据根目录(按 <day>/<day>/<code>/ 组织)",
        json_schema_extra={"yaml_comment": "原始 Wind CSV 根目录"},
    )
    days: List[str] = Field(
        default_factory=list,
        description="交易日列表, 如 20240102",
        json_schema_extra={"yaml_comment": "交易日(YYYYMMDD)列表"},
    )
    codes: Optional[List[str]] = Field(
        default=None,
        description="股票代码列表(与 constituents 二选一)",
        json_schema_extra={"yaml_comment": "股票代码列表, 如 ['000001.SZ']"},
    )
    constituents: Optional[str] = Field(
        default=None,
        description="成分股 CSV(含 code 列), 与 codes 二选一",
        json_schema_extra={"yaml_comment": "成分股文件(含 code 列)"},
    )
    max_events_per_shard: Optional[int] = Field(
        default=None,
        description="每个(日, 代码)分片的事件数上限; None=保留全天",
        json_schema_extra={"yaml_comment": "单分片事件数上限(None=全天)"},
    )
    sessions: str = Field(
        default="both",
        description="会话过滤: am(上午)/pm(下午)/both",
        json_schema_extra={"yaml_comment": "时段: am/pm/both"},
    )
    gap_policy: str = Field(
        default="reset",
        description="会话间隔策略: reset(每时段首笔 Δτ=0)/raw(保留原始间隔)",
        json_schema_extra={"yaml_comment": "会话间隔策略: reset/raw"},
    )
    price_scale: float = Field(
        default=10_000.0,
        description="价格整数除以该值得到元",
        json_schema_extra={"yaml_comment": "价格缩放(整数/scale=元)"},
    )

    @field_validator("sessions")
    @classmethod
    def _validate_sessions(cls, v: str) -> str:
        if v not in SESSIONS:
            raise ValueError(f"sessions 必须是 {SESSIONS} 之一, 当前值: {v!r}")
        return v

    @field_validator("gap_policy")
    @classmethod
    def _validate_gap_policy(cls, v: str) -> str:
        if v not in GAP_POLICIES:
            raise ValueError(f"gap_policy 必须是 {GAP_POLICIES} 之一, 当前值: {v!r}")
        return v

    @field_validator("source_format")
    @classmethod
    def _validate_source_format(cls, v: str) -> str:
        if v not in {"wind_csv", "parquet", "csv", "excel", "jsonl"}:
            raise ValueError("source_format 必须是 wind_csv/parquet/csv/excel/jsonl")
        return v

    @field_validator("source_root", "dataset_root", "constituents", mode="before")
    @classmethod
    def _expand_paths(cls, value: str | None) -> str | None:
        return None if value is None else expand_env_value(value)
