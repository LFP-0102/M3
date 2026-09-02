from pathlib import Path

from m3_platform.data_pipeline.orchestrator import shard_paths


def test_shard_paths_discovers_canonical_parquet_layout(tmp_path: Path):
    path = tmp_path / "events" / "day=20240101" / "code=000001.SZ" / "part-0.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"parquet")
    assert shard_paths(tmp_path, ["20240101"]) == [str(path)]
