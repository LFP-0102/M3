import json
from pathlib import Path
import os
import torch
import pytest

from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.preflight import PreflightReport


def test_preflight_reports_missing_manifest_and_checkpoint(tmp_path: Path):
    config = M3Config(
        data={"dataset_root": str(tmp_path / "dataset"), "manifest": str(tmp_path / "manifest.json"), "event_mode": "strict_events"},
        splits={"strategy": "time", "train": ["20240101"], "val": ["20240102"], "test": ["20240103"]},
        train={"tokenizer_checkpoint": str(tmp_path / "tokenizer.pt"), "released_ar_checkpoint": str(tmp_path / "ar.pt")},
    )
    report = PreflightReport.validate(config, tmp_path / "run")
    assert report.errors
    assert any("manifest" in error.lower() for error in report.errors)
    assert any("checkpoint" in error.lower() for error in report.errors)


def test_preflight_detects_split_overlap_and_event_mode(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = {
        "schema_version": "m3.parquet.v1",
        "event_mode": "proxy_events",
        "partitions": [{"path": "events/day=20240101/code=000001.SZ/data.parquet", "size": 0, "sha256": "0" * 64}],
        "source": {},
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = M3Config(
        data={"dataset_root": str(dataset), "manifest": str(dataset / "manifest.json"), "event_mode": "strict_events"},
        splits={"strategy": "time", "train": ["20240101"], "val": ["20240101"], "test": []},
    )
    report = PreflightReport.validate(config, tmp_path / "run")
    assert any("overlap" in error.lower() for error in report.errors)
    assert any("event_mode" in error for error in report.errors)


def test_preflight_rejects_schema_and_unset_env_without_raising(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("M3_DATA_ROOT", raising=False)
    config = M3Config(data={"dataset_root": "${M3_DATA_ROOT}", "manifest": "${M3_DATA_ROOT}/manifest.json", "event_mode": "strict_events"}, splits={"strategy": "time"})
    report = PreflightReport.validate(config, tmp_path)
    assert any("environment" in error.lower() for error in report.errors)


def test_preflight_checks_resume_world_size(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "resume.pt"
    torch.save({"metadata": {"num_gpus": 4}}, checkpoint)
    monkeypatch.setenv("WORLD_SIZE", "2")
    config = M3Config(data={"dataset_root": str(tmp_path), "manifest": str(tmp_path / "missing.json"), "event_mode": "strict_events"}, splits={"strategy": "time"}, distributed={"expected_world_size": 2}, train={"resume_path": str(checkpoint)})
    report = PreflightReport.validate(config, tmp_path)
    assert any("resume" in error.lower() and "world" in error.lower() for error in report.errors)
    config2 = config.model_copy(update={"distributed": config.distributed.model_copy(update={"allow_world_size_change": True})})
    report2 = PreflightReport.validate(config2, tmp_path)
    assert not any("resume" in error.lower() and "world" in error.lower() for error in report2.errors)
    assert any("experimental" in warning.lower() for warning in report2.warnings)


def test_preflight_requires_canonical_schema_and_partition_day_mapping(tmp_path: Path):
    dataset = tmp_path / "dataset"; dataset.mkdir()
    (dataset / "manifest.json").write_text(json.dumps({"schema_version": "old", "event_mode": "strict_events", "partitions": [{"path": "events/file.parquet"}]}), encoding="utf-8")
    config = M3Config(data={"dataset_root": str(dataset), "manifest": str(dataset / "manifest.json"), "event_mode": "strict_events"}, splits={"strategy": "time", "train": ["20240101"]})
    report = PreflightReport.validate(config, tmp_path)
    assert any("schema_version" in error for error in report.errors)
    assert any("map" in error.lower() or "partition" in error.lower() for error in report.errors)
