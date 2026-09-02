"""Distributed process-group init (verbatim from the legacy ``repro/train.py``)."""

from __future__ import annotations

import argparse
import os
import json
import random
import tempfile
import warnings
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist


def _numpy_rng_state_serializable() -> dict[str, Any]:
    import numpy as np
    state = np.random.get_state()
    return {
        "algorithm": str(state[0]),
        "keys": np.asarray(state[1], dtype=np.uint32).tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def validate_resume_state(
    payload: Mapping[str, Any],
    current_world_size: int,
    allow_world_size_change: bool = False,
    allow_legacy_missing_world_size: bool = False,
) -> None:
    """Validate checkpoint/runtime compatibility before loading a resume state.

    World-size changes can alter sampler partitioning and therefore sample order;
    they are rejected unless explicitly enabled.  In compatibility mode the
    payload is marked experimental so downstream provenance can surface it.
    """
    metadata = payload.get("metadata") if isinstance(payload, Mapping) else None
    metadata = metadata if isinstance(metadata, dict) else {}
    saved = metadata.get("world_size", payload.get("world_size", metadata.get("num_gpus", payload.get("num_gpus"))))
    if saved is None:
        if allow_legacy_missing_world_size:
            warnings.warn("checkpoint has no world_size metadata; treating as legacy", RuntimeWarning, stacklevel=2)
            return
        raise ValueError("checkpoint world_size metadata is missing; set allow_legacy_missing_world_size=True for legacy checkpoints")
    try:
        saved_world_size = int(saved)
        current = int(current_world_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint world_size: {saved!r}") from exc
    if saved_world_size == current:
        return
    if not allow_world_size_change:
        raise ValueError(
            f"checkpoint world_size={saved_world_size} does not match current world_size={current}; "
            "set allow_world_size_change=True to enable experimental compatibility mode"
        )
    metadata["experimental_world_size_change"] = True
    metadata["resume_world_size"] = current
    if isinstance(payload, dict):
        payload["metadata"] = metadata
    warnings.warn(
        f"resuming with world_size={current} from checkpoint world_size={saved_world_size}; "
        "run is experimental and may not be sample-order deterministic",
        RuntimeWarning,
        stacklevel=2,
    )


def capture_training_state(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    sampler_cursor: Mapping[str, Any] | None = None,
    data_cursor: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    step: int | None = None,
    epoch: int | None = None,
) -> dict[str, Any]:
    """Capture model/optimizer/scheduler/AMP, cursor and RNG state for resume."""
    unwrapped = model.module if hasattr(model, "module") else model
    meta = dict(metadata or {})
    cursor = dict(data_cursor or sampler_cursor or {})
    amp_state = None if scaler is None else scaler.state_dict()
    state: dict[str, Any] = {
        "model_state_dict": unwrapped.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "amp_state_dict": amp_state,
        "amp_state": amp_state,
        "data_cursor": cursor,
        "sampler_state": cursor,
        "metadata": meta,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "numpy": _numpy_rng_state_serializable(),
            "python": random.getstate(),
        },
    }
    if step is not None:
        state["global_step"] = int(step)
    if epoch is not None:
        state["epoch"] = int(epoch)
    return state


def save_checkpoint_atomic(path: Path, payload: Mapping[str, Any], rank: int = 0) -> None:
    """Write a checkpoint atomically from rank zero, then synchronize ranks."""
    target = Path(path)
    success = False
    if int(rank) == 0:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            torch.save(dict(payload), tmp)
            os.replace(tmp, target)
            success = True
        finally:
            if tmp.exists():
                tmp.unlink()
    if dist.is_available() and dist.is_initialized():
        backend = dist.get_backend()
        device = "cuda" if backend == "nccl" else "cpu"
        flag = torch.tensor([1 if success else 0], device=device)
        dist.broadcast(flag, src=0)
        dist.barrier()
        if int(flag.item()) != 1:
            raise RuntimeError(f"rank-zero checkpoint write failed: {target}")


def _init_distributed(args: argparse.Namespace) -> tuple[int, int, str]:
    """Returns (rank, world_size, device). torchrun injects RANK/WORLD_SIZE."""
    env_rank = os.environ.get("RANK")
    env_world = os.environ.get("WORLD_SIZE")
    if env_rank is not None and env_world is not None:
        rank = int(env_rank)
        world_size = int(env_world)
        if world_size > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            requested = str(getattr(args, "distributed_backend", "auto") or "auto").lower()
            use_cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
            backend = "nccl" if requested in {"auto", "nccl"} and use_cuda else "gloo"
            dist.init_process_group(backend=backend, init_method="env://")
            if backend == "nccl":
                torch.cuda.set_device(local_rank)
                return rank, world_size, f"cuda:{local_rank}"
            return rank, world_size, "cpu" if not torch.cuda.is_available() else str(args.device)
        return rank, world_size, args.device
    if int(args.num_gpus) > 1:
        raise SystemExit(
            "multi-GPU requires torchrun:  torchrun --nproc_per_node=N m3-train ..."
        )
    return 0, 1, args.device
