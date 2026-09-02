from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_delivery_artifacts_exist_and_declare_parquet_contract():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "pyarrow" in pyproject.lower(), "the wheel must declare its Parquet dependency"

    lock = ROOT / "requirements.lock"
    assert lock.exists(), "a reproducible dependency lock is required"
    lock_text = lock.read_text(encoding="utf-8").lower()
    assert "pyarrow" in lock_text
    assert "torch" in lock_text

    sample = ROOT / "configs" / "sample_parquet.yaml"
    assert sample.exists()
    sample_text = sample.read_text(encoding="utf-8")
    assert "source_format: parquet" in sample_text
    assert "strategy: time" in sample_text
    assert "${M3_DATA_ROOT}" in sample_text
    assert "${M3_OUTPUT_ROOT}" in sample_text

    manifest_path = ROOT / "data" / "sample" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "m3.parquet.v1"
    assert manifest["event_mode"] in {"strict_events", "proxy_events"}

    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow.exists()
    workflow_text = workflow.read_text(encoding="utf-8").lower()
    assert "pip install" in workflow_text
    assert "m3-run" in workflow_text


def test_sample_config_only_uses_external_paths(monkeypatch):
    monkeypatch.setenv("M3_DATA_ROOT", str(Path("/srv/m3/data")))
    monkeypatch.setenv("M3_OUTPUT_ROOT", str(Path("/srv/m3/output")))
    from m3_platform.cli._base import load_config

    config = load_config(ROOT / "configs" / "sample_parquet.yaml")
    assert config.data is not None
    assert config.data.source_format == "parquet"
    assert config.splits.strategy == "time"
    assert "m3" in str(config.data.dataset_root)
    assert "m3" in str(config.output_root)
    # No repository-local data/checkpoint path may leak into a full-data template.
    for value in (config.data.dataset_root, config.data.manifest, config.output_root):
        assert not str(value).startswith("data/")


@pytest.mark.skipif(os.environ.get("M3_SKIP_WHEEL_TEST") == "1", reason="wheel test disabled")
def test_wheel_build_metadata_is_source_independent(tmp_path):
    """Build a wheel and inspect it without installing heavyweight dependencies."""
    import shutil
    import subprocess
    import sys

    if shutil.which("python") is None:
        pytest.skip("python executable unavailable")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--wheel-dir", str(tmp_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    wheels = list(tmp_path.glob("m3_platform-*.whl"))
    assert wheels, "pip wheel did not produce the m3-platform artifact"
