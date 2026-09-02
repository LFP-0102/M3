from __future__ import annotations

from pathlib import Path
import typing as tp

import numpy as np
import torch
from torch.utils.data import Dataset


EVENT_FEATURES = 5
LOB_SHAPE = (2, 10, 2)


def audit_time_feature(events: np.ndarray, *, lower: float | None = None, upper: float | None = None) -> dict[str, float | int]:
    """Report time-feature distribution without changing the input array."""
    array = np.asarray(events, dtype=np.float32)
    validate_training_arrays(array)
    values = array[:, 2]
    result: dict[str, float | int] = {
        "count": int(values.size), "min": float(values.min()), "max": float(values.max()),
        "mean": float(values.mean()), "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)), "p99": float(np.quantile(values, 0.99)),
        "outside_count": 0,
    }
    if lower is not None and upper is not None:
        if float(lower) > float(upper):
            raise ValueError("lower must not exceed upper")
        result["outside_count"] = int(((values < float(lower)) | (values > float(upper))).sum())
        result["outside_rate"] = float(result["outside_count"] / max(1, values.size))
    return result


def compute_feature_clip_stats(
    events: np.ndarray,
    *,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous-feature bounds using the paper's 0.5/99.5% rule."""
    validate_training_arrays(events)
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("Expected 0 <= lower_quantile < upper_quantile <= 1")
    array = np.asarray(events, dtype=np.float32)
    return (
        np.quantile(array[:, :3], lower_quantile, axis=0).astype(np.float32),
        np.quantile(array[:, :3], upper_quantile, axis=0).astype(np.float32),
    )


def clip_event_features(events: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    array = np.asarray(events, dtype=np.float32).copy()
    array[:, :3] = np.clip(array[:, :3], np.asarray(lower), np.asarray(upper))
    return array


def validate_training_arrays(events: np.ndarray, lob: np.ndarray | None = None) -> None:
    events_array = np.asarray(events)
    if events_array.ndim != 2 or events_array.shape[1] != EVENT_FEATURES:
        raise ValueError(f"events must have shape [N, 5], got {tuple(events_array.shape)}")
    if events_array.shape[0] == 0:
        raise ValueError("events must contain at least one row")
    if not np.isfinite(events_array[:, :3]).all():
        raise ValueError("continuous event features must be finite")
    if lob is not None:
        lob_array = np.asarray(lob)
        if lob_array.ndim != 4 or tuple(lob_array.shape[1:]) != LOB_SHAPE:
            raise ValueError(f"lob must have shape [N, 2, 10, 2], got {tuple(lob_array.shape)}")
        if lob_array.shape[0] != events_array.shape[0]:
            raise ValueError("events and lob must have the same first dimension")


def load_training_npz(path: str | Path) -> dict[str, np.ndarray]:
    payload = np.load(Path(path), allow_pickle=False)
    if "events" not in payload:
        raise KeyError("training archive must contain an 'events' array")
    result = {"events": np.asarray(payload["events"], dtype=np.float32)}
    if "lob" in payload:
        result["lob"] = np.asarray(payload["lob"], dtype=np.float32)
    if "initial_state" in payload:
        result["initial_state"] = np.asarray(payload["initial_state"], dtype=np.float32)
    validate_training_arrays(result["events"], result.get("lob"))
    return result


class EventWindowDataset(Dataset[torch.Tensor]):
    def __init__(self, events: np.ndarray, window_size: int, stride: int = 1,
                 initial_state: np.ndarray | None = None) -> None:
        validate_training_arrays(events)
        if window_size <= 0 or stride <= 0:
            raise ValueError("window_size and stride must be positive")
        self.events = torch.as_tensor(np.asarray(events, dtype=np.float32))
        self.initial_state = None if initial_state is None else torch.as_tensor(np.asarray(initial_state, dtype=np.float32))
        if self.initial_state is not None and (self.initial_state.ndim != 2 or self.initial_state.shape[0] != len(self.events)):
            raise ValueError("initial_state must be aligned to events with shape [N, n_state]")
        self.window_size = int(window_size)
        self.starts = list(range(0, max(0, len(self.events) - self.window_size + 1), int(stride)))
        if not self.starts:
            raise ValueError("events are shorter than window_size")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> torch.Tensor | dict[str, torch.Tensor]:
        start = self.starts[index]
        events = self.events[start : start + self.window_size]
        if self.initial_state is None:
            return events
        return {"events": events, "initial_state": self.initial_state[start]}


class EventLOBWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        events: np.ndarray,
        lob: np.ndarray,
        window_size: int,
        stride: int = 1,
        initial_state: np.ndarray | None = None,
        initial_state_mode: str = "window",
    ) -> None:
        validate_training_arrays(events, lob)
        if window_size <= 0 or stride <= 0:
            raise ValueError("window_size and stride must be positive")
        self.events = torch.as_tensor(np.asarray(events, dtype=np.float32))
        self.lob = torch.as_tensor(np.asarray(lob, dtype=np.float32))
        self.initial_state = None if initial_state is None else torch.as_tensor(np.asarray(initial_state, dtype=np.float32))
        if initial_state_mode not in {"window", "file_proxy"}:
            raise ValueError("initial_state_mode must be 'window' or 'file_proxy'")
        self.initial_state_mode = initial_state_mode
        if self.initial_state is not None:
            if self.initial_state.ndim == 1 and initial_state_mode == "file_proxy":
                if self.initial_state.shape[0] < 1:
                    raise ValueError("file-level initial_state must contain at least one value")
            elif self.initial_state.ndim != 2 or self.initial_state.shape[0] != self.events.shape[0]:
                raise ValueError(
                    "initial_state must be window-aligned with shape [N, n_state]; "
                    "a file-level [n_state] value cannot be broadcast without changing semantics"
                )
        self.window_size = int(window_size)
        self.starts = list(range(0, max(0, len(self.events) - self.window_size + 1), int(stride)))
        if not self.starts:
            raise ValueError("events are shorter than window_size")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.starts[index]
        item: dict[str, torch.Tensor] = {
            "events": self.events[start : start + self.window_size],
            "lob": self.lob[start],
        }
        if self.initial_state is not None:
            item["initial_state"] = self.initial_state if self.initial_state.ndim == 1 else self.initial_state[start]
        return item
