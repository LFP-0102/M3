import json
from pathlib import Path

from m3_platform.common.run_context import RunContext
from m3_platform.data_pipeline.contract import DatasetManifest
from m3_platform.runtime_config.pipeline_config import M3Config


def test_capture_and_write_contains_runtime_and_dataset_fingerprints(tmp_path: Path):
    manifest = DatasetManifest(
        schema_version="m3.parquet.v1",
        event_mode="strict_events",
        partitions=[],
        dataset_content_hash="content-hash",
    )
    config = M3Config(
        output_root=str(tmp_path),
        data={"dataset_root": str(tmp_path), "manifest": str(tmp_path / "manifest.json"), "event_mode": "strict_events"},
        splits={"strategy": "time"},
        train={"seed": 123},
    )
    ctx = RunContext.capture(config, manifest, tmp_path)
    path = ctx.write(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["config"]["train"]["seed"] == 123
    assert payload["manifest_hash"] == manifest.manifest_hash()
    assert payload["dataset_content_hash"] == "content-hash"
    assert payload["event_mode"] == "strict_events"
    assert payload["seed"] == 123
    assert payload["world_size"] >= 1
    assert "python_version" in payload and "pytorch_version" in payload
    assert "git_revision" in payload

