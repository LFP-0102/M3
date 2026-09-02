from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
import typing as tp
import random
import hashlib
import json

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from m3_platform.model_train.dist import validate_resume_state, save_checkpoint_atomic, capture_training_state

from vq_order_model.ar_model_w_lob.config import OrderARConfig
from vq_order_model.ar_model_w_lob.model import build_order_ar_model_with_lob, compute_lob_lm_loss


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _merge_resume_metadata(metadata: dict[str, tp.Any], resume_payload: tp.Mapping[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Merge auditable resume markers/config metadata into the next checkpoint."""
    merged = dict(metadata)
    if not isinstance(resume_payload, tp.Mapping):
        return merged
    prior = resume_payload.get("metadata")
    if isinstance(prior, tp.Mapping):
        for key in ("experimental_world_size_change", "resume_world_size"):
            if key in prior:
                merged[key] = prior[key]
        if "config_snapshot" in prior and "config_snapshot" not in merged:
            merged["config_snapshot"] = prior["config_snapshot"]
        if "config_hash" in prior and "config_hash" not in merged:
            merged["config_hash"] = prior["config_hash"]
    return merged


def train_autoregressive(
    config: OrderARConfig,
    dataloader: tp.Iterable[dict[str, torch.Tensor]],
    *,
    epochs: int = 1,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
    max_steps: int | None = None,
    resume_path: str | Path | None = None,
    metadata: dict[str, tp.Any] | None = None,
    validation_dataloader: tp.Iterable[dict[str, torch.Tensor]] | None = None,
    best_checkpoint_path: str | Path | None = None,
    monthly_checkpoint_path: str | Path | None = None,
    mixed_precision: str = "none",
    grad_accum_steps: int = 1,
    warmup_steps: int = 0,
    lr_schedule: str = "constant",
    save_every: int | None = None,
    eval_every: int | None = None,
    gradient_checkpointing: bool = False,
    rank: int = 0,
    world_size: int = 1,
    allow_world_size_change: bool = False,
) -> dict[str, tp.Any]:
    """Train the LOB-conditioned AR model with author-style training features.

    New knobs (all default to the legacy behavior so existing callers/tests are
    unchanged):

    - ``mixed_precision="bf16"``: forward/backward under ``torch.autocast`` bf16
      with fp32 master weights (no GradScaler needed for bf16).
    - ``grad_accum_steps``: optimizer step every N micro-batches; ``steps``
      counts optimizer steps and ``max_steps`` caps them (matches the author's
      ``batch_size`` x ``grad_accum_steps`` semantics).
    - ``warmup_steps`` / ``lr_schedule="cosine"``: linear warmup then cosine
      decay over ``max_steps``; scheduler state is persisted for resume.
    - ``save_every`` / ``eval_every``: checkpoint/validation cadence in
      optimizer steps (``None`` = every step, legacy behavior).
    - ``gradient_checkpointing``: enables Llama gradient checkpointing.
    - ``rank`` / ``world_size``: wraps the model in ``DistributedDataParallel``
      when ``world_size > 1``; only rank 0 writes checkpoints; each rank's
      ``data_cursor`` is persisted for resume.
    """
    if mixed_precision not in ("none", "bf16"):
        raise ValueError(f"mixed_precision must be 'none' or 'bf16', got {mixed_precision!r}")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}")
    grad_accum_steps = int(grad_accum_steps)
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")
    world_size = int(world_size)
    rank = int(rank)
    use_distributed = world_size > 1
    target = torch.device(device)
    config = replace(config, gradient_checkpointing=bool(gradient_checkpointing))
    metadata = dict(metadata or {})
    metadata.setdefault("world_size", world_size)
    metadata.setdefault("rank", rank)
    config_snapshot = config.to_dict()
    metadata.setdefault("config_snapshot", config_snapshot)
    metadata.setdefault(
        "config_hash",
        hashlib.sha256(json.dumps(config_snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest(),
    )

    model = build_order_ar_model_with_lob(config).to(target)
    if use_distributed:
        if target.type != "cuda":
            raise ValueError("DistributedDataParallel requires CUDA devices")
        model = DDP(model, device_ids=[int(target.index)])

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    resume_payload: dict[str, tp.Any] | None = None
    if resume_path is not None:
        resume_payload = torch.load(Path(resume_path), map_location=target, weights_only=False)
        validate_resume_state(resume_payload, world_size, allow_world_size_change=allow_world_size_change)
        metadata = _merge_resume_metadata(metadata, resume_payload)

    # The cosine decay horizon is the *original* total step budget. LambdaLR's
    # lambda is code, not state, so resuming with a different max_steps would
    # silently re-scale the schedule; persist the total and reuse it on resume.
    schedule_total: int | None = None
    scheduler: LambdaLR | None = None
    if lr_schedule == "cosine":
        resume_total = None
        if resume_payload is not None:
            resume_total = resume_payload.get("scheduler_total_steps")
        schedule_total = (
            int(resume_total)
            if resume_total is not None
            else (int(max_steps) if max_steps is not None else None)
        )
        if schedule_total is not None:
            total_steps = schedule_total

            def _lr_lambda(step: int) -> float:
                if warmup_steps and step < warmup_steps:
                    return float(step) / float(warmup_steps)
                progress = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

            scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
        elif warmup_steps:
            scheduler = LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, float(step) / float(warmup_steps)))

    history: list[dict[str, float]] = []
    steps = 0
    data_cursor: dict[str, tp.Any] | None = None
    epoch_index = 0
    current_month: str | None = None
    best_val_loss = float("inf")
    resume_start_epoch = 0

    if resume_payload is not None:
        payload = resume_payload
        loaded_config = OrderARConfig.from_dict(payload.get("ar_config") or {})
        # Gradient checkpointing is a runtime memory setting, not architecture:
        # the flag on the current run wins so resuming with/without it still matches.
        loaded_config.gradient_checkpointing = bool(gradient_checkpointing)
        if loaded_config != config:
            raise ValueError("resume checkpoint ar_config does not match requested config")
        _unwrap(model).load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        steps = int(payload.get("global_step", payload.get("step", 0)))
        resume_start_epoch = int(payload.get("epoch", 0))
        saved_cursor = payload.get("data_cursor")
        if isinstance(saved_cursor, dict) and all(isinstance(key, int) for key in saved_cursor):
            data_cursor = saved_cursor.get(rank)
        else:
            data_cursor = saved_cursor if rank == 0 else None
        if scheduler is not None and "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
            # Recompute the current lr: optimizer.load_state_dict restored the lr
            # from save time, which may be stale (e.g. decayed to ~0) if the
            # schedule was rebuilt with a different horizon. LambdaLR only
            # rewrites param_groups on step(), so force it now.
            for group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                group["lr"] = float(lr)
        rng_state = payload.get("rng_state", {})
        if isinstance(rng_state, dict) and isinstance(rng_state.get("torch"), torch.Tensor):
            # The CPU generator state is always stored as a CPU tensor; map_location
            # may have moved it onto CUDA, and set_rng_state needs it back on CPU.
            torch.set_rng_state(rng_state["torch"].cpu())
        if isinstance(rng_state, dict) and isinstance(rng_state.get("cuda"), torch.Tensor):
            # get_rng_state returns CPU bytes; map_location may have moved them to
            # CUDA. set_rng_state wants a torch.ByteTensor, so normalize on CPU.
            torch.cuda.set_rng_state(torch.ByteTensor(rng_state["cuda"].cpu()))
        if isinstance(rng_state, dict) and rng_state.get("python") is not None:
            random.setstate(rng_state["python"])
        if isinstance(rng_state, dict) and rng_state.get("numpy") is not None:
            import numpy as np
            numpy_state = rng_state["numpy"]
            if isinstance(numpy_state, dict):
                np.random.set_state((
                    str(numpy_state.get("algorithm", "MT19937")),
                    np.asarray(numpy_state.get("keys", []), dtype=np.uint32),
                    int(numpy_state.get("pos", 0)),
                    int(numpy_state.get("has_gauss", 0)),
                    float(numpy_state.get("cached_gaussian", 0.0)),
                ))
            else:
                np.random.set_state(numpy_state)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_counter = 0
    last_saved_step = -1

    def _collective_cursor() -> dict[str, tp.Any] | None:
        """Gather every rank's cursor before a rank-zero checkpoint write."""
        if not (use_distributed and dist.is_available() and dist.is_initialized()):
            return data_cursor
        gathered: list[dict[str, tp.Any] | None] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, data_cursor)
        return {i: value for i, value in enumerate(gathered)}

    def _sync_save_decision(local_improved: bool) -> bool:
        """Make checkpoint branch decisions identical on every rank."""
        if not (use_distributed and dist.is_available() and dist.is_initialized()):
            return local_improved
        backend = dist.get_backend()
        decision_device = target if backend == "nccl" else torch.device("cpu")
        decision = torch.tensor([1 if local_improved else 0], device=decision_device, dtype=torch.int64)
        dist.broadcast(decision, src=0)
        return bool(decision.item())

    def _maybe_save_latest(step: int, metrics: dict[str, float], *, force: bool = False) -> None:
        nonlocal last_saved_step
        if checkpoint_path is None or step == last_saved_step:
            return
        if not force and save_every is not None and step % int(save_every) != 0:
            return
        cursor_for_save = _collective_cursor()
        # Keep cadence state aligned across ranks; otherwise rank zero could
        # skip the next gather while another rank still enters it.
        last_saved_step = step
        checkpoint_metadata = dict(metadata)
        checkpoint_metadata["current_month"] = current_month or checkpoint_metadata.get("current_month")
        _save_ar_checkpoint(
            model, checkpoint_path, optimizer, step, metrics, scheduler=scheduler,
            data_cursor=cursor_for_save, epoch=epoch_index, metadata=checkpoint_metadata,
            schedule_total_steps=schedule_total,
        )

    for epoch_index in range(resume_start_epoch, int(epochs)):
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch_index)
        for batch in dataloader:
            cursor = batch.get("data_cursor")
            if resume_path is not None and data_cursor is not None and isinstance(cursor, dict):
                if _cursor_key(cursor) <= _cursor_key(data_cursor):
                    continue
            input_ids = batch["input_ids"].to(target, dtype=torch.long)
            lob = batch["lob"].to(target, dtype=torch.float32)
            if bool(config.use_lob_prefix) and "initial_state" not in batch:
                raise ValueError("LOB-conditioned training requires initial_state for every batch")
            initial_state = batch.get("initial_state", torch.ones(input_ids.shape[0], 6, device=target)).to(target, dtype=torch.float32)

            if mixed_precision == "bf16":
                with torch.autocast(device_type=target.type, dtype=torch.bfloat16):
                    if bool(config.use_lob_prefix):
                        loss, metrics = compute_lob_lm_loss(
                            model, input_ids, lob, initial_state,
                            vocab_size=config.vocab_size, bos_token_id=config.bos_token_id,
                        )
                    else:
                        outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                        loss = outputs.loss
                        metrics = {"loss": float(loss.detach().item())}
            else:
                if bool(config.use_lob_prefix):
                    loss, metrics = compute_lob_lm_loss(
                        model, input_ids, lob, initial_state,
                        vocab_size=config.vocab_size, bos_token_id=config.bos_token_id,
                    )
                else:
                    outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                    loss = outputs.loss
                    metrics = {"loss": float(loss.detach().item())}

            if grad_accum_steps > 1:
                loss = loss / grad_accum_steps
            loss.backward()
            accum_counter += 1
            data_cursor = cursor if isinstance(cursor, dict) else {"batch_index": steps}
            if batch.get("month") is not None:
                current_month = str(batch["month"])
            if accum_counter % grad_accum_steps != 0:
                continue
            accum_counter = 0
            if float(grad_clip) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            if scheduler is not None:
                scheduler.step()
            if validation_dataloader is not None and (eval_every is None or steps % int(eval_every) == 0):
                val_metrics = _evaluate_autoregressive(model, config, validation_dataloader, target)
                metrics = {**metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
                if best_checkpoint_path is not None:
                    improved = _sync_save_decision(val_metrics["loss"] < best_val_loss)
                    if improved:
                        best_val_loss = val_metrics["loss"]
                        checkpoint_metadata = dict(metadata)
                        checkpoint_metadata["current_month"] = current_month or checkpoint_metadata.get("current_month")
                        cursor_for_save = _collective_cursor()
                        _save_ar_checkpoint(
                            model, best_checkpoint_path, optimizer, steps, metrics, scheduler=scheduler,
                            data_cursor=cursor_for_save, epoch=epoch_index, metadata=checkpoint_metadata,
                            schedule_total_steps=schedule_total,
                        )
            # Append only after validation so history reflects the metrics used
            # for checkpoint selection (including val_loss when enabled).
            history.append(metrics)
            _maybe_save_latest(steps, metrics)
            if max_steps is not None and steps >= int(max_steps):
                _maybe_save_latest(steps, metrics, force=True)
                return {"steps": steps, "history": history, "last": metrics, "model": model}
        optimizer.zero_grad(set_to_none=True)  # discard partial accumulation across epochs

    if history:
        _maybe_save_latest(steps, history[-1], force=True)
    if monthly_checkpoint_path is not None:
        cursor_for_save = _collective_cursor()
        _save_ar_checkpoint(
            model, monthly_checkpoint_path, optimizer, steps, history[-1] if history else {},
            scheduler=scheduler, data_cursor=cursor_for_save, epoch=epoch_index, metadata=metadata,
            schedule_total_steps=schedule_total,
        )
    return {"steps": steps, "history": history, "last": history[-1] if history else {}, "model": model}


def _cursor_key(cursor: dict[str, tp.Any]) -> tuple[int, tp.Any, int]:
    file_part = cursor.get("file_index", cursor.get("file", ""))
    batch_part = int(cursor.get("batch_index", -1))
    # Integer file keys (e.g. the streaming loader's epoch tag) must compare
    # numerically; strings fall back to lexicographic for the legacy loaders.
    if isinstance(file_part, int):
        return (0, file_part, batch_part)
    return (1, str(file_part), batch_part)


@torch.no_grad()
def _evaluate_autoregressive(model: nn.Module, config: OrderARConfig, dataloader: tp.Iterable[dict[str, torch.Tensor]], device: torch.device) -> dict[str, float]:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, dtype=torch.long)
        lob = batch["lob"].to(device, dtype=torch.float32)
        state = batch["initial_state"].to(device, dtype=torch.float32)
        loss, _ = compute_lob_lm_loss(model, input_ids, lob, state, vocab_size=config.vocab_size, bos_token_id=config.bos_token_id)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    loss_sum = float(sum(losses))
    n_batches = len(losses)
    if dist.is_initialized() and dist.get_world_size() > 1:
        tensor = torch.tensor([loss_sum, float(n_batches)], device=device, dtype=torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        loss_sum, n_batches = float(tensor[0]), int(tensor[1])
    return {"loss": float(loss_sum / max(1, n_batches)), "batches": float(n_batches)}


def _save_ar_checkpoint(
    model: nn.Module,
    path: str | Path,
    optimizer: torch.optim.Optimizer,
    steps: int,
    metrics: dict[str, float],
    *,
    data_cursor: dict[str, tp.Any] | None = None,
    metadata: dict[str, tp.Any] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    epoch: int | None = None,
    schedule_total_steps: int | None = None,
) -> None:
    unwrapped = _unwrap(model)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    payload = capture_training_state(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler_cursor=data_cursor,
        metadata=meta,
        step=steps,
        epoch=epoch,
    )
    payload.update({
        "format": "m3_ar_training_checkpoint_v1",
        "ar_config": unwrapped.config.to_dict(),
        "metrics": dict(metrics),
        "current_month": meta.get("current_month"),
        "scheduler_total_steps": schedule_total_steps,
    })
    # Keep metadata keys stable and explicit for audit/report consumers.
    for key in ("world_size", "rank", "manifest_hash", "dataset_content_hash", "schema_version", "event_mode"):
        if key in meta and meta[key] is not None:
            payload["metadata"].setdefault(key, meta[key])
    save_checkpoint_atomic(Path(path), payload, rank=int(meta.get("rank", 0)))
