import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from m3_platform.model_train.data import build_dataset_reader
from m3_platform.runtime_config.data_config import DataConfig


@pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow not installed")
def test_parquet_reader_reconstructs_npz_payload(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 4
    events = np.arange(n * 5, dtype=np.float32).reshape(n, 5)
    lob = np.arange(n * 40, dtype=np.float32).reshape(n, 2, 10, 2)
    initial = np.arange(n * 6, dtype=np.float32).reshape(n, 6)
    times = np.arange(n, dtype=np.int64)
    path = tmp_path / "events" / "day=20240101" / "code=000001.SZ" / "part-0.parquet"
    path.parent.mkdir(parents=True)
    table = pa.table({
        "relative_open_price": events[:, 0], "log_volume": events[:, 1],
        "delta_time_seconds": events[:, 2], "action": events[:, 3], "side": events[:, 4],
        "times": times,
        "lob": pa.FixedSizeListArray.from_arrays(pa.array(lob.reshape(-1)), 40),
        "initial_state": pa.FixedSizeListArray.from_arrays(pa.array(initial.reshape(-1)), 6),
    })
    pq.write_table(table, path)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema_version": "m3.parquet.v1", "event_mode": "strict_events",
        "partitions": [{"path": "events/day=20240101/code=000001.SZ/part-0.parquet"}],
    }), encoding="utf-8")
    config = DataConfig(dataset_root=str(tmp_path), manifest=str(tmp_path / "manifest.json"), event_mode="strict_events")
    payload = next(iter(build_dataset_reader(config)))
    np.testing.assert_allclose(payload["events"], events)
    np.testing.assert_allclose(payload["lob"], lob)
    np.testing.assert_allclose(payload["initial_state"], initial)
