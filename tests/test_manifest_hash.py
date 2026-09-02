from pathlib import Path

from m3_platform.data_pipeline.contract import DatasetManifest, PartitionRecord
from m3_platform.data_pipeline.hashing import compute_dataset_content_hash
import pytest


def test_content_hash_changes_with_bytes_but_not_manifest_metadata(tmp_path: Path):
    shard = tmp_path / "20240101" / "000001.parquet"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"one")
    record = PartitionRecord(path="20240101/000001.parquet", size=3, sha256="ignored")
    h1 = compute_dataset_content_hash(tmp_path, [record])
    shard.write_bytes(b"two")
    h2 = compute_dataset_content_hash(tmp_path, [record])
    assert h1 != h2
    manifest = DatasetManifest.from_dict({
        "schema_version": "m3.parquet.v1", "event_mode": "proxy_events",
        "paper_encoding": {}, "partitions": [record.model_dump()], "source": {"format": "parquet"},
    })
    changed = manifest.model_copy(update={"source": {"format": "parquet", "note": "x"}})
    assert manifest.manifest_hash() != changed.manifest_hash()

@pytest.mark.parametrize("name", ["C:/outside.parquet", "../outside.parquet", "a/../../outside.parquet"])
def test_content_hash_rejects_absolute_or_traversal_paths(tmp_path: Path, name: str):
    with pytest.raises(ValueError):
        compute_dataset_content_hash(tmp_path, [PartitionRecord(path=name)])
