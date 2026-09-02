"""Data loaders and window helpers for AR training.

Verbatim relocation of the loader/helper logic from the legacy ``repro/train.py``;
nested closures were hoisted to module scope with their closure variables made
explicit parameters (no behavior change).  See :mod:`m3_platform.model_train.service`.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, IterableDataset, get_worker_info
from m3_platform.data_pipeline.parquet_io import ParquetDatasetReader
from m3_platform.runtime_config.data_config import DataConfig

from vq_order_model.training.data import (
    EventLOBWindowDataset,
    EventWindowDataset,
    clip_event_features,
    compute_feature_clip_stats,
)
from vq_order_model.vq_tokenizer2.data import FeatureClipStats
from vq_order_model.vq_tokenizer2.tokenizer import TickAwareTokenizerBundle


#: Column order the feature clip is applied in (paper preprocessing order).
clip_column_order = ("relative_open_price", "log_volume", "delta_time_seconds")


class ParquetEventDataset(IterableDataset):
    """Deterministic, shard-streaming reader for the canonical Parquet contract.

    The iterator yields one NumPy payload per partition, preserving the legacy
    ``events/lob/initial_state/times`` shapes. Rank and worker partitioning occur
    before any caller-side shuffle, so full datasets are never concatenated.
    """

    def __init__(self, config: DataConfig, *, rank: int = 0, world_size: int = 1) -> None:
        super().__init__()
        self.config = config
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        root = Path(config.dataset_root)
        manifest_path = Path(config.manifest)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        self.root = root
        self.manifest_path = manifest_path
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mode = self.manifest.get("event_mode")
        if mode not in {"strict_events", "proxy_events"}:
            raise ValueError("dataset manifest must declare event_mode")
        if mode != config.event_mode:
            raise ValueError(f"manifest event_mode={mode!r} != config event_mode={config.event_mode!r}")
        records = self.manifest.get("partitions") or []
        if not records:
            raise ValueError(f"dataset manifest has no partitions: {manifest_path}")
        self.partitions = sorted(str(r["path"] if isinstance(r, dict) else r) for r in records)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        workers = worker.num_workers if worker is not None else 1
        slots = self.world_size * workers
        slot = self.rank * workers + worker_id
        reader = ParquetDatasetReader(self.root)
        for index, relpath in enumerate(self.partitions):
            if index % slots != slot:
                continue
            payload = next(reader.iter_shards([relpath]))
            payload = dict(payload)
            payload["partition"] = relpath
            yield payload


def build_dataset_reader(config: DataConfig, *, rank: int = 0, world_size: int = 1) -> IterableDataset:
    """Build the canonical Parquet reader used by full-data training/evaluation."""
    if config.source_format != "parquet":
        raise ValueError("build_dataset_reader only supports canonical parquet; use NPZ loaders for small_repro")
    return ParquetEventDataset(config, rank=rank, world_size=world_size)


# ---------------------------------------------------------------------------
# streaming window loader
# ---------------------------------------------------------------------------
class StreamingWindowLoader:
    """IterableDataset over pre-tokenized window files (m3_platform.data_pipeline.tokenize).

    All ranks derive the same deterministic global file order (sorted, then
    optionally shuffled with ``shuffle_seed``).  Each rank consumes a contiguous
    slice of that stream of exactly ``budget = total // world_size // batch *
    batch`` windows, so every rank yields the same number of batches per epoch
    (no DDP deadlock) while seeing disjoint data.  Windows within a segment are
    optionally shuffled with a per-(file, epoch) seed, so the stream is exactly
    reproducible for resume.  At most one window file plus one batch is resident
    at a time.
    """

    def __init__(
        self,
        root,
        *,
        batch_size: int,
        window_size: int,
        bos_token_id: int | None,
        rank: int = 0,
        world_size: int = 1,
        shuffle_seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.batch_size = int(batch_size)
        self.window_size = int(window_size)
        self.bos_token_id = None if bos_token_id is None else int(bos_token_id)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle_seed = int(shuffle_seed)
        self._epoch = 0
        self._batch_counter = 0

        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if int(manifest.get("window_size", 0)) != self.window_size:
            raise ValueError(
                f"{root} manifest window_size={manifest.get('window_size')} != --window-size {self.window_size}"
            )
        self.codebook_size = int(manifest["codebook_size"])
        shards = [s for s in manifest["shards"] if int(s["n_windows"]) > 0]
        if not shards:
            raise ValueError(f"{root} manifest has no shards with windows")
        self.relpaths = [f"{s['day']}/{s['code']}/windows.pt" for s in shards]
        self.counts = [int(s["n_windows"]) for s in shards]
        self.days = [str(s["day"]) for s in shards]
        offsets = np.cumsum([0] + self.counts).astype(np.int64)
        self.offsets = offsets
        self.total = int(offsets[-1])
        self.budget = (self.total // self.world_size) // self.batch_size * self.batch_size
        if self.budget == 0 and self.world_size > 1:
            raise ValueError(
                f"{root}: {self.total} windows < world_size({self.world_size}) * batch_size({self.batch_size}); "
                "reduce world_size or batch_size"
            )
        order = np.argsort(np.asarray(self.relpaths))
        if self.shuffle_seed:
            np.random.RandomState(self.shuffle_seed).shuffle(order)
        start_ord = self.rank * self.budget
        end_ord = start_ord + self.budget
        segments: list[tuple[str, str, int, int]] = []
        for file_index in order.tolist():
            lo = max(start_ord, int(self.offsets[file_index]))
            hi = min(end_ord, int(self.offsets[file_index + 1]))
            if lo < hi:
                segments.append((self.relpaths[file_index], self.days[file_index],
                                 int(lo - self.offsets[file_index]), int(hi - self.offsets[file_index])))
        self.segments = segments
        self.num_batches_per_epoch = self.budget // self.batch_size

    @property
    def empty(self) -> bool:
        return self.num_batches_per_epoch <= 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _load(self, relpath: str) -> dict[str, torch.Tensor]:
        payload = torch.load(self.root / relpath, map_location="cpu", weights_only=False)
        if payload["codes"].ndim != 2 or payload["codes"].shape[1] != self.window_size:
            raise ValueError(f"{relpath}: codes shape {tuple(payload['codes'].shape)} != [n, {self.window_size}]")
        return payload

    def _emit(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch["data_cursor"] = {"file_index": self._epoch, "batch_index": self._batch_counter}
        self._batch_counter += 1
        return batch

    @staticmethod
    def _prepend_bos(codes: torch.Tensor, bos_token_id: int) -> torch.Tensor:
        bos = torch.full((codes.shape[0], 1), bos_token_id, dtype=codes.dtype)
        return torch.cat([bos, codes], dim=1)

    def _batch_from_tensors(self, payload: dict[str, torch.Tensor], window_idx: np.ndarray, day: str, relpath: str) -> dict[str, torch.Tensor]:
        codes = payload["codes"][window_idx]
        if self.bos_token_id is not None:
            codes = self._prepend_bos(codes, self.bos_token_id)
        return {
            "input_ids": codes,
            "lob": payload["lob"][window_idx],
            "initial_state": payload["initial_state"][window_idx],
            "month": day,
            "window_ids": [(relpath, int(w)) for w in window_idx],
        }

    def _make_multi_batch(self, entries: list[tuple[str, str, int]]) -> dict[str, torch.Tensor]:
        by_file: dict[str, list[int]] = {}
        for relpath, _day, window_index in entries:
            by_file.setdefault(relpath, []).append(window_index)
        code_parts: list[torch.Tensor] = []
        lob_parts: list[torch.Tensor] = []
        state_parts: list[torch.Tensor] = []
        for relpath, window_indices in by_file.items():
            payload = self._load(relpath)
            win = np.asarray(window_indices, dtype=np.int64)
            code_parts.append(payload["codes"][win])
            lob_parts.append(payload["lob"][win])
            state_parts.append(payload["initial_state"][win])
        codes = torch.cat(code_parts, dim=0)
        if self.bos_token_id is not None:
            codes = self._prepend_bos(codes, self.bos_token_id)
        return {
            "input_ids": codes,
            "lob": torch.cat(lob_parts, dim=0),
            "initial_state": torch.cat(state_parts, dim=0),
            "month": entries[0][1],
            "window_ids": [(relpath, int(w)) for relpath, _day, w in entries],
        }

    def _segment_rng(self, relpath: str, epoch: int) -> np.random.RandomState | None:
        if not self.shuffle_seed:
            return None
        digest = hashlib.sha256(relpath.encode("utf-8")).digest()
        path_seed = int.from_bytes(digest[:8], "big") % (2**31)
        seed = (self.shuffle_seed * 1_000_003 + epoch * 1_000_007 + path_seed) % (2**31)
        return np.random.RandomState(seed)

    def __iter__(self):
        self._batch_counter = 0
        epoch = self._epoch
        carry: list[tuple[str, str, int]] = []
        for relpath, day, w_start, w_end in self.segments:
            payload = self._load(relpath)
            window_idx = np.arange(w_start, w_end)
            rng = self._segment_rng(relpath, epoch)
            if rng is not None:
                rng.shuffle(window_idx)
            n_full = len(window_idx) // self.batch_size
            for batch_index in range(n_full):
                win = window_idx[batch_index * self.batch_size : (batch_index + 1) * self.batch_size]
                yield self._emit(self._batch_from_tensors(payload, win, day, relpath))
            carry.extend((relpath, day, int(w)) for w in window_idx[n_full * self.batch_size :])
            while len(carry) >= self.batch_size:
                batch_entries = carry[: self.batch_size]
                carry = carry[self.batch_size :]
                yield self._emit(self._make_multi_batch(batch_entries))
        if carry:
            raise RuntimeError(f"{self.root}: rank budget not a multiple of batch_size (loader bug)")


# ---------------------------------------------------------------------------
# in-memory path helpers
# ---------------------------------------------------------------------------
def load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        if "events" not in payload or "lob" not in payload or "initial_state" not in payload:
            raise ValueError(f"{path} must contain events/lob/initial_state (run m3-prepare first)")
        return {
            "events": np.asarray(payload["events"], dtype=np.float32),
            "lob": np.asarray(payload["lob"], dtype=np.float32),
            "initial_state": np.asarray(payload["initial_state"], dtype=np.float32),
        }


def expand_shards(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if not Path(pattern).exists() else [Path(pattern)]
        for match in matches:
            if match.is_file() and match not in files:
                files.append(match)
    if not files:
        raise FileNotFoundError(f"no shard files matched: {patterns}")
    return files


def encode_windows(
    bundle: TickAwareTokenizerBundle, base: EventLOBWindowDataset, batch_size: int, device: str
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    loader = DataLoader(base, batch_size=batch_size, shuffle=False)
    for batch in loader:
        codes = bundle.encode(batch["events"], device=device)
        if codes.ndim == 3:
            codes = codes.squeeze(1)
        chunks.append(codes.cpu().to(torch.long))
    return torch.cat(chunks, dim=0)


def bounds_from_stats(stats: FeatureClipStats) -> tuple[np.ndarray, np.ndarray]:
    by_name = dict(zip(stats.feature_order, zip(stats.lower, stats.upper)))
    missing = [name for name in clip_column_order if name not in by_name]
    if missing:
        raise ValueError(f"tokenizer feature_clip lacks {missing}: {stats.feature_order}")
    pairs = [by_name[name] for name in clip_column_order]
    return (
        np.asarray([p[0] for p in pairs], dtype=np.float32),
        np.asarray([p[1] for p in pairs], dtype=np.float32),
    )


def build_preencoded(
    payloads: list[dict[str, np.ndarray]],
    *,
    window_size: int,
    stride: int,
    batch_size: int,
    device: str,
    bundle: TickAwareTokenizerBundle,
) -> list[dict[str, torch.Tensor]]:
    """Encode every window once; returns dict datasets consumed by the AR loop."""
    entries: list[dict[str, torch.Tensor]] = []
    for payload in payloads:
        base = EventLOBWindowDataset(
            payload["events"], payload["lob"], window_size, stride=stride,
            initial_state=payload["initial_state"], initial_state_mode="window",
        )
        codes = encode_windows(bundle, base, batch_size, device)
        entries.append({"base": base, "codes": codes})
    return entries


class _PreencodedDataset(Dataset):
    def __init__(self, entry: dict, config) -> None:
        self.entry = entry
        self.config = config

    def __len__(self) -> int:
        return len(self.entry["base"])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.entry["base"][index]
        ids = self.entry["codes"][index]
        if self.config.bos_token_id is not None:
            ids = torch.cat([ids.new_full((1,), int(self.config.bos_token_id)), ids])
        return {"input_ids": ids, "lob": item["lob"], "initial_state": item["initial_state"]}


class _CursorLoader:
    """Re-iterable loader: a plain generator would be exhausted after epoch 1."""

    def __init__(self, dataset, batch_size: int, tag: str) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.tag = tag

    def __iter__(self):
        for batch_index, batch in enumerate(DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)):
            batch["data_cursor"] = {"file": self.tag, "batch_index": batch_index}
            batch["month"] = self.tag
            yield batch
