import json
from pathlib import Path

from m3_platform.cli.prepare import main


def test_missing_required_partition_returns_nonzero_and_no_manifest(tmp_path: Path):
    out = tmp_path / "out"
    code = main(["--source-format", "wind_csv", "--source-root", str(tmp_path / "missing"),
                 "--days", "20240102", "--codes", "000001.SZ", "--output-root", str(out)])
    assert code == 1
    assert not (out / "shards" / "manifest.json").exists()


def test_missing_partition_does_not_destroy_existing_output(tmp_path: Path):
    out = tmp_path / "out"
    shards = out / "shards"
    shards.mkdir(parents=True)
    marker = shards / "manifest.json"
    marker.write_text('{"legacy_npz": true}', encoding="utf-8")
    code = main(["--source-format", "wind_csv", "--source-root", str(tmp_path / "missing"),
                 "--days", "20240102", "--codes", "000001.SZ", "--output-root", str(out)])
    assert code == 1
    assert marker.read_text(encoding="utf-8") == '{"legacy_npz": true}'


def test_malformed_partition_is_aggregated_and_existing_output_survives(tmp_path: Path, monkeypatch):
    from m3_platform.data_pipeline.convert import wind_csv
    out = tmp_path / "out" / "shards"
    out.mkdir(parents=True)
    marker = out / "manifest.json"
    marker.write_text('{"legacy_npz": true}', encoding="utf-8")
    monkeypatch.setattr(wind_csv, "build_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad csv")))
    raw = tmp_path / "raw" / "20240102" / "20240102" / "000001.SZ"
    raw.mkdir(parents=True)
    (raw / "逐笔委托.csv").write_text("x", encoding="utf-8")
    (raw / "行情.csv").write_text("x", encoding="utf-8")
    code = main(["--source-format", "wind_csv", "--source-root", str(tmp_path / "raw"),
                 "--days", "20240102", "--codes", "000001.SZ", "--output-root", str(tmp_path / "out")])
    assert code == 1
    assert marker.read_text(encoding="utf-8") == '{"legacy_npz": true}'


def test_multiple_malformed_partitions_are_listed(tmp_path: Path, monkeypatch):
    from m3_platform.data_pipeline.convert import wind_csv
    monkeypatch.setattr(wind_csv, "build_events", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad csv")))
    for day in ("20240102", "20240103"):
        raw = tmp_path / "raw" / day / day / "000001.SZ"
        raw.mkdir(parents=True)
        (raw / "逐笔委托.csv").write_text("x", encoding="utf-8")
        (raw / "行情.csv").write_text("x", encoding="utf-8")
    from m3_platform.data_pipeline.convert.errors import PreparationError
    from m3_platform.data_pipeline.orchestrator import M3Pipeline
    from m3_platform.runtime_config.pipeline_config import M3Config
    cfg = M3Config(output_root=str(tmp_path / "out"), prepare={"source_root": str(tmp_path / "raw"), "days": ["20240102", "20240103"], "codes": ["000001.SZ"]})
    import pytest
    with pytest.raises(PreparationError) as exc:
        M3Pipeline(cfg, output_root=tmp_path / "out").run_prepare(False)
    assert "20240102/000001.SZ" in str(exc.value) and "20240103/000001.SZ" in str(exc.value)


def test_overwrite_failure_preserves_existing_output(tmp_path: Path):
    out = tmp_path / "out"
    shards = out / "shards"; shards.mkdir(parents=True)
    marker = shards / "manifest.json"; marker.write_text("old", encoding="utf-8")
    code = main(["--source-format", "wind_csv", "--source-root", str(tmp_path / "missing"),
                 "--days", "20240102", "--codes", "000001.SZ", "--output-root", str(out), "--force"])
    assert code == 1
    assert marker.read_text(encoding="utf-8") == "old"
