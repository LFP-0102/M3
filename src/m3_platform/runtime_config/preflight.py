"""Fail-fast validation before expensive training/evaluation stages."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from m3_platform.common.paths import resolve
from m3_platform.data_pipeline.contract import DatasetManifest
from m3_platform.data_pipeline.hashing import compute_dataset_content_hash
from m3_platform.runtime_config.data_config import expand_env_path
from m3_platform.runtime_config.pipeline_config import M3Config


@dataclass
class PreflightReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def validate(cls, config: M3Config, output_root: Path) -> "PreflightReport":
        report = cls()
        output_root = Path(output_root)
        report.checks["output_root"] = str(output_root)
        _check_splits(config, report)
        _check_distributed(config, report)
        _check_checkpoints(config, report)
        if config.data is not None:
            _check_manifest(config, report)
        return report

    def raise_for_errors(self) -> None:
        if self.errors:
            detail = "\n".join(f"- {item}" for item in self.errors)
            raise ValueError(f"preflight failed:\n{detail}")

    def model_dump(self) -> dict[str, Any]:
        return {"errors": list(self.errors), "warnings": list(self.warnings), "checks": dict(self.checks)}


def _check_splits(config: M3Config, report: PreflightReport) -> None:
    splits = config.splits
    sets = {name: set(getattr(splits, name)) for name in ("train", "val", "test")}
    if config.data is not None:
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sorted(sets[left] & sets[right])
            if overlap:
                report.errors.append(f"split overlap between {left} and {right}: {', '.join(overlap)}")
    if config.data is not None and splits.strategy == "time":
        for name, values in sets.items():
            if any(not re.fullmatch(r"\d{8}", value) for value in values):
                report.errors.append(f"time split {name} contains non-date partition")
    report.checks["split_strategy"] = splits.strategy


def _check_distributed(config: M3Config, report: PreflightReport) -> None:
    dist = config.distributed
    env_world = os.environ.get("WORLD_SIZE")
    if env_world is not None:
        try:
            actual = int(env_world)
            if actual < 1:
                raise ValueError
        except ValueError:
            report.errors.append(f"invalid WORLD_SIZE={env_world!r}")
        else:
            report.checks["world_size"] = actual
            if dist.expected_world_size is not None and actual != dist.expected_world_size:
                report.errors.append(
                    f"WORLD_SIZE={actual} does not match expected_world_size={dist.expected_world_size}"
                )
    elif dist.expected_world_size is not None:
        report.checks["world_size"] = 1
        if dist.expected_world_size != 1:
            report.warnings.append("WORLD_SIZE is not set; assuming local preflight world_size=1")


def _check_checkpoints(config: M3Config, report: PreflightReport) -> None:
    train = config.train
    if train is None:
        return
    for label, raw in (
        ("tokenizer checkpoint", train.tokenizer_checkpoint),
        ("released AR checkpoint", train.released_ar_checkpoint),
        ("resume checkpoint", train.resume_path),
    ):
        if not raw:
            continue
        try:
            path = expand_env_path(raw)
        except ValueError as exc:
            report.errors.append(f"{label}: {exc}")
            continue
        path = resolve(path)
        if not path.is_file():
            report.errors.append(f"missing {label}: {path}")
        elif label == "resume checkpoint":
            try:
                import torch
                payload = torch.load(path, map_location="cpu", weights_only=False)
                meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}
                saved_world = meta.get("num_gpus", payload.get("world_size") if isinstance(payload, dict) else None)
                current_world = int(os.environ.get("WORLD_SIZE", "1"))
                if saved_world is not None and int(saved_world) != current_world:
                    if config.distributed.allow_world_size_change:
                        report.warnings.append("experimental resume with changed world_size; sampler/cursor equivalence is not guaranteed")
                    else:
                        report.errors.append(f"resume checkpoint world_size={saved_world} does not match current world_size={current_world}")
            except Exception as exc:
                report.errors.append(f"resume checkpoint metadata unreadable: {exc}")


def _check_manifest(config: M3Config, report: PreflightReport) -> None:
    data = config.data
    assert data is not None
    if not data.dataset_root or not data.manifest:
        report.errors.append("dataset selection missing: pass --dataset-name so dataset_root and manifest can be resolved")
        return
    try:
        root = expand_env_path(data.dataset_root)
    except ValueError as exc:
        report.errors.append(f"dataset_root: {exc}")
        root = Path(data.dataset_root)
    if not root.is_absolute():
        root = resolve(root)
    try:
        manifest_path = expand_env_path(data.manifest)
    except ValueError as exc:
        report.errors.append(f"manifest: {exc}")
        manifest_path = Path(data.manifest)
    if not manifest_path.is_absolute():
        manifest_path = resolve(manifest_path)
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    if not root.exists():
        report.errors.append(f"missing dataset root: {root}")
    if not manifest_path.is_file():
        report.errors.append(f"missing manifest: {manifest_path}")
        return
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if raw.get("event_mode") and raw.get("event_mode") != data.event_mode:
            report.errors.append(f"event_mode mismatch: config={data.event_mode}, manifest={raw.get('event_mode')}")
        if "partitions" not in raw:
            if raw.get("legacy_npz"):
                report.warnings.append("legacy_npz manifest: canonical parquet hash checks skipped")
                return
            report.errors.append("manifest must contain canonical partitions (or explicit legacy_npz=true)")
            return
        manifest = DatasetManifest.from_dict(raw)
        if manifest.schema_version != "m3.parquet.v1":
            report.errors.append(f"schema_version must be m3.parquet.v1, got {manifest.schema_version}")
        if data.source_format != "parquet":
            report.errors.append(f"full canonical config requires source_format=parquet, got {data.source_format}")
        if manifest.event_mode != data.event_mode:
            report.errors.append(f"event_mode mismatch: config={data.event_mode}, manifest={manifest.event_mode}")
        expected_manifest_hash = raw.get("manifest_hash")
        if not expected_manifest_hash:
            report.errors.append("manifest missing manifest_hash")
        elif expected_manifest_hash != manifest.manifest_hash():
            report.errors.append("manifest_hash mismatch")
        if not root.exists():
            return
        try:
            actual_content_hash = compute_dataset_content_hash(root, manifest.partitions)
        except Exception as exc:
            report.errors.append(f"dataset content hash error: {exc}")
        else:
            expected_content_hash = raw.get("dataset_content_hash")
            if not expected_content_hash:
                report.errors.append("manifest missing dataset_content_hash")
            elif expected_content_hash != actual_content_hash:
                report.errors.append("dataset_content_hash mismatch")
        _check_partition_days(manifest, config, report)
        report.checks.update({"manifest": str(manifest_path), "manifest_hash": manifest.manifest_hash(), "event_mode": manifest.event_mode})
    except Exception as exc:
        report.errors.append(f"invalid manifest: {exc}")


def _check_partition_days(manifest: DatasetManifest, config: M3Config, report: PreflightReport) -> None:
    available: set[str] = set()
    for record in manifest.partitions:
        match = re.search(r"(?:^|/)day=(\d{8})(?:/|$)", record.path)
        if match:
            available.add(match.group(1))
    if not available and config.data is not None and config.splits.strategy == "time":
        report.errors.append("unable to map partition days from canonical manifest paths")
        return
    for split_name in ("train", "val", "test"):
        for day in getattr(config.splits, split_name):
            if available and day not in available:
                report.errors.append(f"missing manifest partition for {split_name} day {day}")
