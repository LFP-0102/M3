"""Optional PyArrow-backed streaming Parquet serialization."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator, Mapping, Sequence
import numpy as np
from .contract import DatasetMetadata, PartitionRecord
from .hashing import _file_sha256


def _arrow():
    try:
        import pyarrow as pa, pyarrow.parquet as pq
        return pa, pq
    except ImportError as exc:
        raise ImportError("Parquet support requires optional dependency 'pyarrow'") from exc


def write_parquet_shard(path: Path, payload: Mapping[str, np.ndarray], metadata: DatasetMetadata) -> PartitionRecord:
    pa, pq = _arrow()
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(payload["events"])
    events = np.asarray(payload["events"])
    table_data = {name: pa.array(events[:, i]) for i, name in enumerate(("relative_open_price", "log_volume", "delta_time_seconds", "action", "side"))}
    table_data["times"] = pa.array(np.asarray(payload["times"]))
    lob = np.asarray(payload["lob"], dtype=np.float32).reshape(n, -1)
    initial = np.asarray(payload["initial_state"], dtype=np.float32).reshape(n, -1)
    table_data["lob"] = pa.FixedSizeListArray.from_arrays(pa.array(lob.ravel()), lob.shape[1])
    table_data["initial_state"] = pa.FixedSizeListArray.from_arrays(pa.array(initial.ravel()), initial.shape[1])
    pq.write_table(pa.table(table_data), path)
    return PartitionRecord(path=path.name, size=path.stat().st_size, sha256=_file_sha256(path))


class ParquetDatasetReader:
    def __init__(self, root: Path): self.root = Path(root)

    def iter_shards(self, partitions: Sequence[str] | None = None) -> Iterator[dict[str, np.ndarray]]:
        _, pq = _arrow()
        paths = [self.root / p for p in partitions] if partitions is not None else sorted(self.root.rglob("*.parquet"))
        for path in paths:
            data = pq.read_table(path).to_pydict()
            n = len(data["times"])
            events = np.column_stack([data[k] for k in ("relative_open_price", "log_volume", "delta_time_seconds", "action", "side")]).astype(np.float32)
            lob = np.asarray(data["lob"], dtype=np.float32)
            initial = np.asarray(data["initial_state"], dtype=np.float32)
            if len(events) != n or lob.shape[0] != n or initial.shape[0] != n:
                raise ValueError(f"row-count mismatch in {path}")
            if lob.ndim != 2 or lob.shape[1] != 40: raise ValueError(f"lob must contain 40 values in {path}")
            if initial.ndim != 2 or initial.shape[1] != 6: raise ValueError(f"initial_state must contain 6 values in {path}")
            yield {"events": events, "lob": lob.reshape(n, 2, 10, 2), "initial_state": initial, "times": np.asarray(data["times"], dtype=np.int64)}

