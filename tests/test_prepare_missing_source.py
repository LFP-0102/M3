import json
from pathlib import Path

from m3_platform.cli.prepare import main


def test_missing_required_partition_returns_nonzero_and_no_manifest(tmp_path: Path):
    out = tmp_path / "out"
    code = main(["--source-format", "wind_csv", "--source-root", str(tmp_path / "missing"),
                 "--days", "20240102", "--codes", "000001.SZ", "--output-root", str(out)])
    assert code == 1
    assert not (out / "shards" / "manifest.json").exists()

