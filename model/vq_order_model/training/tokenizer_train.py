from __future__ import annotations

from pathlib import Path
import typing as tp

import torch
from torch import nn

from vq_order_model.vq_tokenizer2.model import compute_losses


Batch = tuple[torch.Tensor, torch.Tensor]


def tokenizer_health_check(metrics: dict[str, float], *, codebook_size: int,
                           min_perplexity: float = 50.0, min_code_usage: int = 2,
                           unique_codes: int | None = None) -> None:
    """Fail fast when a tokenizer is effectively using a collapsed codebook."""
    perplexity = float(metrics.get("code_perplexity", float("nan")))
    usage = float(metrics.get("microbatch_code_usage", float("nan")))
    threshold = min(float(min_perplexity), max(2.0, float(codebook_size) * 0.01))
    if (not torch.isfinite(torch.tensor(perplexity))) or perplexity < threshold or usage < min_code_usage \
            or (unique_codes is not None and int(unique_codes) < min_code_usage):
        raise ValueError(
            f"tokenizer codebook health check failed: perplexity={perplexity:.3g}, "
            f"code_usage={usage:.3g}, unique_codes={unique_codes}, codebook_size={codebook_size}"
        )


def _move_batch(batch: tp.Any, device: torch.device) -> Batch:
    if isinstance(batch, dict):
        return batch["events"].to(device), batch.get("initial_state", torch.ones(batch["events"].shape[0], 6)).to(device)
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return batch[0].to(device), batch[1].to(device)
    features = batch.to(device)
    return features, torch.ones(features.shape[0], 6, device=device)


def train_tokenizer(
    model: nn.Module,
    dataloader: tp.Iterable[tp.Any],
    *,
    epochs: int = 1,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
    max_steps: int | None = None,
    tick_size: float = 0.01,
    open_tick_weight: float = 0.001,
) -> dict[str, tp.Any]:
    target = torch.device(device)
    model.to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    history: list[dict[str, float]] = []
    steps = 0
    model.train()
    # A short loader must be repeated enough times for max_steps to be meaningful.
    epoch_count = int(epochs)
    if max_steps is not None and hasattr(dataloader, "__len__"):
        batches_per_epoch = max(1, len(dataloader))  # type: ignore[arg-type]
        epoch_count = max(epoch_count, (int(max_steps) + batches_per_epoch - 1) // batches_per_epoch)
    for _ in range(epoch_count):
        for raw_batch in dataloader:
            events, state = _move_batch(raw_batch, target)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_losses(
                model,
                events,
                state,
                tick_size=float(tick_size),
                time_zero_eps=0.0,
                time_zero_threshold=0.5,
                open_tick_weight=float(open_tick_weight),
                time_zero_weight=0.0,
                time_positive_weight=0.0,
            )
            loss.backward()
            if float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            steps += 1
            history.append(metrics)
            if checkpoint_path is not None:
                _save_tokenizer_checkpoint(model, checkpoint_path, optimizer, steps, metrics)
            if max_steps is not None and steps >= int(max_steps):
                return {"steps": steps, "history": history, "last": metrics}
    return {"steps": steps, "history": history, "last": history[-1] if history else {}}


def _save_tokenizer_checkpoint(model: nn.Module, path: str | Path, optimizer: torch.optim.Optimizer, steps: int, metrics: dict[str, float]) -> None:
    unwrapped = model.module if hasattr(model, "module") else model
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
            "model_state_dict": unwrapped.state_dict(),
            "model_config": unwrapped.config.to_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": int(steps),
            "metrics": dict(metrics),
            "decode_policy": {"time_mode": "reconstruction", "time_zero_threshold": 0.5},
        }
    torch.save(payload, Path(path))
