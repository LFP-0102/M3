import json
from pathlib import Path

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

