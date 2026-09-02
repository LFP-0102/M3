"""Canonical data contract models for M3 datasets."""
from __future__ import annotations

from typing import Any, Literal, Mapping
import json
import hashlib
from pydantic import BaseModel, ConfigDict, Field


class PartitionRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    path: str
    size: int | None = None
    sha256: str | None = None


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: str = "m3.parquet.v1"
    event_mode: Literal["strict_events", "proxy_events"]
    paper_encoding: Mapping[str, Any] = Field(default_factory=dict)


class DatasetManifest(DatasetMetadata):
    partitions: list[PartitionRecord] = Field(default_factory=list)
    source: Mapping[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetManifest":
        # Accept both canonical partitions and legacy shard records.
        if "partitions" not in data and "shards" in data:
            data = dict(data)
            data["partitions"] = [
                {"path": s.get("path") or s.get("output", ""), **{k: s[k] for k in ("size", "sha256") if k in s}}
                for s in data.get("shards", []) if isinstance(s, dict)
            ]
        return cls.model_validate(data)

    def to_canonical_json(self) -> str:
        payload = self.model_dump(mode="json", exclude_none=True, exclude={"manifest_hash", "dataset_content_hash"})
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def manifest_hash(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()
