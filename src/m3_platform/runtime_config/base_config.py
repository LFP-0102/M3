"""BaseConfig: shared foundation for all M3 stage configs.

Adapted from XJTU-ODPlatform's runtime_config/base_config.py — keeps the
``extra="forbid"`` strictness and the audit-snapshot / sensitive-mask /
field-group helpers, but drops the object-detection-specific fields.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Dict, List

from pydantic import BaseModel, ConfigDict


class BaseConfig(BaseModel):
    """All stage configs share strict field checking and audit helpers.

    - ``extra="forbid"``: reject typo'd / unknown keys in YAML/JSON/CLI.
    - ``to_audit_snapshot()`` / ``from_audit_snapshot()``: experiment reuse.
    """

    model_config = ConfigDict(extra="forbid")

    FRAMEWORK_ONLY_FIELDS: ClassVar[set[str]] = set()
    SENSITIVE_MASK: ClassVar[str] = "***"

    # ------------------------------------------------------------------
    # audit snapshot (experiment reproducibility)
    # ------------------------------------------------------------------
    def to_audit_snapshot(self) -> Dict[str, Any]:
        return {
            "config_class": self.__class__.__name__,
            "config_module": self.__class__.__module__,
            "frozen_at": datetime.now().isoformat(timespec="seconds"),
            "values": self.model_dump(),
        }

    @classmethod
    def from_audit_snapshot(cls, snapshot: Dict[str, Any]) -> "BaseConfig":
        expected = cls.__name__
        got = snapshot.get("config_class")
        if got != expected:
            raise ValueError(
                f"快照来自配置类 {got!r}, 不能恢复到 {expected!r}. "
                f"请用 {got}.from_audit_snapshot(snapshot)."
            )
        return cls(**snapshot.get("values", {}))

    # ------------------------------------------------------------------
    # sensitive-field masking
    # ------------------------------------------------------------------
    def mask_sensitive_dump(self) -> Dict[str, Any]:
        dump = self.model_dump()
        for field_name, field_info in self.__class__.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if not isinstance(extra, dict):
                continue
            if not extra.get("sensitive"):
                continue
            if dump.get(field_name) is None:
                continue
            dump[field_name] = self.SENSITIVE_MASK
        return dump

    @classmethod
    def sensitive_field_names(cls) -> set[str]:
        result: set[str] = set()
        for name, field_info in cls.model_fields.items():
            extra = field_info.json_schema_extra or {}
            if isinstance(extra, dict) and extra.get("sensitive"):
                result.add(name)
        return result

    # ------------------------------------------------------------------
    # field metadata (used by the YAML generator)
    # ------------------------------------------------------------------
    def get_field_groups(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = {}
        for field_name, field_info in self.__class__.model_fields.items():
            extra = field_info.json_schema_extra or {}
            group = extra.get("group", "其他") if isinstance(extra, dict) else "其他"
            groups.setdefault(group, []).append(field_name)
        return groups

    def get_field_metadata(self, field_name: str) -> Dict[str, Any]:
        if field_name not in self.__class__.model_fields:
            raise ValueError(f"字段 '{field_name}' 不存在")
        field_info = self.__class__.model_fields[field_name]
        metadata: Dict[str, Any] = {
            "description": field_info.description,
            "default": field_info.default,
            "examples": [],
            "tips": [],
            "yaml_comment": field_info.description,
            "group": "其他",
            "sensitive": False,
        }
        if isinstance(field_info.json_schema_extra, dict):
            metadata.update(field_info.json_schema_extra)
        return metadata
