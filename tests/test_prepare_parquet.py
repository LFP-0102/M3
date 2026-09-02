import json
from pathlib import Path

import numpy as np
import pytest

pyarrow = pytest.importorskip("pyarrow")

from m3_platform.data_pipeline.convert.parquet import ParquetConverter
from m3_platform.data_pipeline.parquet_io import write_parquet_shard
from m3_platform.data_pipeline.contract import DatasetMetadata


def _payload(n=2):
    return {
        "events": np.arange(n * 5, dtype=np.float32).reshape(n, 5),
        "lob": np.zeros((n, 2, 10, 2), dtype=np.float32),
        "initial_state": np.zeros((n, 6), dtype=np.float32),
        "times": np.arange(n, dtype=np.int64),
    }


def test_parquet_converter_copies_canonical_partitions(tmp_path: Path):
    source = tmp_path / "source"
    src_file = source / "events" / "day=20240102" / "code=000001.SZ" / "part-000.parquet"
    write_parquet_shard(src_file, _payload(), DatasetMetadata(event_mode="strict_events"))
    (source / "manifest.json").write_text(json.dumps({"event_mode": "strict_events"}), encoding="utf-8")
    out = tmp_path / "out"
    manifest = ParquetConverter().convert(source, out, days=["20240102"], codes=["000001.SZ"])
    assert (out / "events/day=20240102/code=000001.SZ/part-000.parquet").exists()
    assert manifest.event_mode == "strict_events"
    assert manifest.partitions[0].path.startswith("events/")
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["manifest_hash"] and saved["dataset_content_hash"]

