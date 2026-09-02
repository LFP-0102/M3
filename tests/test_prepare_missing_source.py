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
