"""Train an M3 VQ tokenizer and a LOB-conditioned AR model on prepared shards.

Two data paths are supported (same semantics as the legacy ``repro/train.py``):

1. In-memory (default, for local dev / tests): pass ``--train-shards`` NPZ
   files produced by ``m3-prepare``.  Every window is encoded up front, so this
   is only practical for small corpora.
2. Streaming (for large / full-market training): pass ``--tokenized-root``, a
   tree of pre-tokenized ``windows.pt`` files produced by ``m3-tokenize``.  One
   shard's windows are held in memory at a time, so memory stays bounded no
   matter the corpus size.  Combine with ``torchrun --nproc_per_node=N`` for
   multi-GPU DDP.

New training knobs (author-style recipe): ``--mixed-precision bf16``,
``--grad-accum-steps``, ``--warmup-steps``, ``--lr-schedule cosine``,
``--save-every``, ``--eval-every``, ``--gradient-checkpointing``.

Checkpoints written (all loadable by the released loaders / cached-LOB rollout):
    tokenizer.pt   VQ tokenizer (decode_policy: reconstruction time)
    ar_latest.pt   step-level resumable AR state (data cursor + RNG + scheduler)
    ar_best.pt     selected by validation loss when --val-shards is given
    feature_clip.npz, metadata.json, history.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader

from m3_platform.common.logging_utils import get_logger
from m3_platform.model_train.data import (
    StreamingWindowLoader,
    _CursorLoader,
    _PreencodedDataset,
    bounds_from_stats,
    build_preencoded,
    clip_column_order,
    clip_event_features,
    compute_feature_clip_stats,
    expand_shards,
    load_shard,
)
from m3_platform.model_train.dist import _init_distributed
from m3_platform.model_train.dist import validate_resume_state
from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive
from vq_order_model.training.data import EventWindowDataset
from vq_order_model.training.tokenizer_train import train_tokenizer, tokenizer_health_check
from vq_order_model.vq_tokenizer2.config import Tokenizer2Config
from vq_order_model.vq_tokenizer2.data import FeatureClipStats
from vq_order_model.vq_tokenizer2.model import TickAwareVQOrderTokenizer
from vq_order_model.vq_tokenizer2.tokenizer import TickAwareTokenizerBundle

logger = get_logger(logger_name="m3_platform.model_train")


def _train_ar(
    args: argparse.Namespace,
    config,
    train_loader,
    val_loader,
    *,
    rank: int,
    world_size: int,
    device: str,
    metadata: dict,
) -> dict:
    started = time.time()
    resume_path = getattr(args, "resume_path", None)
    result = train_autoregressive(
        config,
        train_loader,
        epochs=int(args.ar_epochs),
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.ar_steps,
        device=device,
        checkpoint_path=str(args.output_dir / "ar_latest.pt"),
        best_checkpoint_path=str(args.output_dir / "ar_best.pt") if val_loader is not None else None,
        validation_dataloader=val_loader,
        mixed_precision=args.mixed_precision,
        grad_accum_steps=args.grad_accum_steps,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        save_every=args.save_every,
        eval_every=args.eval_every,
        gradient_checkpointing=args.gradient_checkpointing,
        rank=rank,
        world_size=world_size,
        metadata=metadata,
        resume_path=resume_path,
        allow_world_size_change=bool(getattr(args, "allow_world_size_change", False)),
    )
    history = result["history"]
    if rank == 0:
        logger.info(
            f"[ar] done in {time.time() - started:.1f}s, steps={result['steps']}, "
            f"loss={history[-1].get('loss') if history else None}"
        )
    return result


def _main_streaming(args: argparse.Namespace, rank: int, world_size: int, device: str, out: Path) -> dict:
    manifest = json.loads((Path(args.tokenized_root) / "manifest.json").read_text(encoding="utf-8"))
    config = get_order_ar_config(
        args.model_size, use_lob_prefix=True, codebook_size=int(manifest["codebook_size"])
    )
    bos_token_id = int(config.bos_token_id) if config.bos_token_id is not None else None
    train_loader = StreamingWindowLoader(
        args.tokenized_root,
        batch_size=args.batch_size,
        window_size=args.window_size,
        bos_token_id=bos_token_id,
        rank=rank,
        world_size=world_size,
        shuffle_seed=args.shuffle_seed,
    )
    val_loader = None
    if args.val_tokenized_root is not None:
        val_loader = StreamingWindowLoader(
            args.val_tokenized_root,
            batch_size=args.batch_size,
            window_size=args.window_size,
            bos_token_id=bos_token_id,
            rank=rank,
            world_size=world_size,
            shuffle_seed=args.shuffle_seed,
        )
        if val_loader.empty and world_size == 1:
            logger.info("[ar] validation set too small; skipping validation")
            val_loader = None
    if rank == 0:
        logger.info(
            f"[ar] streaming {args.model_size} ({config.n_params_approx / 1e6:.2f}M params) on "
            f"{train_loader.total} windows, {train_loader.num_batches_per_epoch} batches/epoch/rank, "
            f"{args.ar_steps} optimizer steps (grad_accum={args.grad_accum_steps})"
        )
    result = _train_ar(
        args, config, train_loader, val_loader, rank=rank, world_size=world_size, device=device,
        metadata={k: v for k, v in {
            "model_size": args.model_size,
            "tokenized_root": str(args.tokenized_root),
            "shuffle_seed": args.shuffle_seed,
            "streaming": True,
            "grad_accum_steps": args.grad_accum_steps,
            "warmup_steps": args.warmup_steps,
            "lr_schedule": args.lr_schedule,
            "mixed_precision": args.mixed_precision,
            "num_gpus": world_size,
            "world_size": world_size,
            "rank": rank,
            "manifest_hash": manifest.get("manifest_hash"),
            "dataset_content_hash": manifest.get("dataset_content_hash"),
            "schema_version": manifest.get("schema_version"),
            "event_mode": manifest.get("event_mode"),
        }.items() if v is not None},
    )
    if rank == 0:
        (out / "history.json").write_text(
            json.dumps({"tokenizer": [], "ar": result["history"]}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "metadata.json").write_text(
            json.dumps(
                {
                    "data_path": "tokenized",
                    "tokenized_root": str(args.tokenized_root),
                    "model_size": args.model_size,
                    "window_size": args.window_size,
                    "stride": int(manifest["stride"]),
                    "ar_steps": int(result["steps"]),
                    "grad_accum_steps": args.grad_accum_steps,
                    "warmup_steps": args.warmup_steps,
                    "lr_schedule": args.lr_schedule,
                    "mixed_precision": args.mixed_precision,
                    "shuffle_seed": args.shuffle_seed,
                    "num_gpus": world_size,
                    "seed": args.seed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(json.dumps({"output_dir": str(out), "ar_steps": int(result["steps"])}, ensure_ascii=False))
    return result


def _main_inmemory(args: argparse.Namespace, rank: int, world_size: int, device: str, out: Path) -> dict:
    train_files = expand_shards(args.train_shards)
    val_files = expand_shards(args.val_shards) if args.val_shards else []
    train_payloads = [load_shard(path) for path in train_files]
    val_payloads = [load_shard(path) for path in val_files]
    if rank == 0:
        logger.info(
            f"[train] {len(train_files)} train shards, {sum(len(p['events']) for p in train_payloads)} train events; "
            f"{len(val_files)} val shards, {sum(len(p['events']) for p in val_payloads)} val events"
        )

    # 0.5/99.5 percentile clip stats (paper preprocessing), computed on TRAIN data only.
    # The clip actually applied everywhere is the TOKENIZER's own stats: for an external
    # tokenizer (e.g. the released base) its frozen clip keeps encoding consistent with
    # its training distribution; for a locally trained tokenizer we embed the local stats
    # into the checkpoint right after training.
    concatenated = np.concatenate([p["events"] for p in train_payloads], axis=0)
    local_lower, local_upper = compute_feature_clip_stats(concatenated)

    # ---- tokenizer --------------------------------------------------------
    if args.tokenizer_checkpoint is not None and args.tokenizer_checkpoint.exists():
        logger.info(f"[tokenizer] reusing {args.tokenizer_checkpoint}")
        bundle = TickAwareTokenizerBundle.load(args.tokenizer_checkpoint, device=device)
        if bundle.feature_clip is None:
            raise ValueError(
                f"{args.tokenizer_checkpoint} has no feature_clip; encoding would not match its "
                "training distribution. Use a checkpoint with embedded clip stats."
            )
        clip_stats = bundle.feature_clip
    else:
        clip_stats = FeatureClipStats(
            feature_order=clip_column_order,
            lower_quantile=0.005,
            upper_quantile=0.995,
            lower=tuple(float(v) for v in local_lower),
            upper=tuple(float(v) for v in local_upper),
            sample_count=(len(concatenated),) * len(clip_column_order),
        )

    lower, upper = bounds_from_stats(clip_stats)
    np.savez(out / "feature_clip.npz", lower=lower, upper=upper)
    for payload in train_payloads + val_payloads:
        payload["events"] = clip_event_features(payload["events"], lower, upper)

    tokenizer_history: list[dict] = []
    if args.tokenizer_checkpoint is None or not args.tokenizer_checkpoint.exists():
        tokenizer_config = Tokenizer2Config(
            seq_len=args.window_size,
            max_seq_len=args.window_size,
            d_model=384,
            ff_dim=1536,
            n_layers=3,
            n_heads=6,
            latent_dim=128,
            codebook_size=32768,
        )
        tokenizer_model = TickAwareVQOrderTokenizer(tokenizer_config)
        # reuse the already-clipped payloads: tokenizer and AR must see the same clipping
        tokenizer_dataset = ConcatDataset(
            [
                EventWindowDataset(p["events"], args.window_size, stride=max(args.stride, 64),
                                   initial_state=p["initial_state"])
                for p in train_payloads
            ]
        )
        tokenizer_loader = DataLoader(tokenizer_dataset, batch_size=args.tokenizer_batch_size, shuffle=False)
        logger.info(f"[tokenizer] training on {len(tokenizer_dataset)} windows x {args.tokenizer_steps} steps")
        started = time.time()
        result = train_tokenizer(
            tokenizer_model,
            tokenizer_loader,
            epochs=int(args.tokenizer_epochs),
            max_steps=args.tokenizer_steps,
            device=device,
            checkpoint_path=str(out / "tokenizer.pt"),
        )
        tokenizer_history = result["history"]
        logger.info(f"[tokenizer] done in {time.time() - started:.1f}s, loss={result['last'].get('loss')}")
        with torch.no_grad():
            sample = torch.from_numpy(train_payloads[0]["events"][: args.window_size]).unsqueeze(0)
            sample_codes = tokenizer_model.encode_codes(sample.to(device, dtype=torch.float32))
            unique_codes = int(torch.unique(sample_codes).numel())
        tokenizer_health_check(result["last"], codebook_size=tokenizer_model.config.codebook_size,
                               unique_codes=unique_codes)
        # embed the clip stats so any later loader (rollout, minimal_inference) clips identically
        checkpoint = torch.load(out / "tokenizer.pt", map_location="cpu", weights_only=False)
        checkpoint["feature_clip"] = clip_stats.to_dict()
        torch.save(checkpoint, out / "tokenizer.pt")
        bundle = TickAwareTokenizerBundle.load(out / "tokenizer.pt", device=device)

    # ---- AR ---------------------------------------------------------------
    config = get_order_ar_config(
        args.model_size,
        use_lob_prefix=True,
        codebook_size=int(bundle.config.codebook_size),
    )

    train_entries = build_preencoded(
        train_payloads, window_size=args.window_size, stride=args.stride,
        batch_size=args.batch_size, device=device, bundle=bundle,
    )
    train_dataset = ConcatDataset([_PreencodedDataset(e, config) for e in train_entries])
    train_loader = _CursorLoader(train_dataset, args.batch_size, "train")

    val_loader = None
    if val_payloads:
        val_entries = build_preencoded(
            val_payloads, window_size=args.window_size, stride=args.stride,
            batch_size=args.batch_size, device=device, bundle=bundle,
        )
        val_dataset = ConcatDataset([_PreencodedDataset(e, config) for e in val_entries])
        val_loader = list(_CursorLoader(val_dataset, args.batch_size, "val"))

    if rank == 0:
        logger.info(
            f"[ar] training {args.model_size} ({config.n_params_approx / 1e6:.2f}M params) on "
            f"{len(train_dataset)} windows, {args.ar_steps} steps"
        )
    result = _train_ar(
        args, config, train_loader, val_loader, rank=rank, world_size=world_size, device=device,
        metadata={
            "train_shards": [str(f) for f in train_files],
            "model_size": args.model_size,
            "grad_accum_steps": args.grad_accum_steps,
            "warmup_steps": args.warmup_steps,
            "lr_schedule": args.lr_schedule,
            "mixed_precision": args.mixed_precision,
        },
    )
    history = result["history"]
    if rank == 0:
        (out / "history.json").write_text(
            json.dumps({"tokenizer": tokenizer_history, "ar": history}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "metadata.json").write_text(
            json.dumps(
                {
                    "train_shards": [str(f) for f in train_files],
                    "val_shards": [str(f) for f in val_files],
                    "model_size": args.model_size,
                    "window_size": args.window_size,
                    "stride": args.stride,
                    "tokenizer_steps": len(tokenizer_history),
                    "ar_steps": int(result["steps"]),
                    "grad_accum_steps": args.grad_accum_steps,
                    "warmup_steps": args.warmup_steps,
                    "lr_schedule": args.lr_schedule,
                    "mixed_precision": args.mixed_precision,
                    "feature_clip": {"lower": lower.tolist(), "upper": upper.tolist(), "quantiles": [0.005, 0.995]},
                    "seed": args.seed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(json.dumps({"output_dir": str(out), "ar_steps": int(result["steps"])}, ensure_ascii=False))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train M3 tokenizer + LOB-conditioned AR model on prepared shards.")
    parser.add_argument("--train-shards", nargs="+", default=None, help="Globs or paths of training events.npz.")
    parser.add_argument("--val-shards", nargs="*", default=None, help="Optional validation shards (enables ar_best.pt).")
    parser.add_argument("--tokenized-root", type=Path, default=None,
                        help="Pre-tokenized window root (m3-tokenize) for the streaming path.")
    parser.add_argument("--val-tokenized-root", type=Path, default=None,
                        help="Pre-tokenized validation windows for the streaming path.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-checkpoint", type=Path, default=None,
                        help="Existing tokenizer to reuse (e.g. model/tokenizer/base/best.pt). Default: train one.")
    parser.add_argument("--model-size", default="tiny", choices=("tiny", "small", "base", "large", "xlarge"))
    parser.add_argument("--window-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--tokenizer-steps", type=int, default=1500)
    parser.add_argument("--tokenizer-batch-size", type=int, default=8)
    parser.add_argument("--tokenizer-epochs", type=int, default=1,
                        help="Minimum passes over the windows; short loaders repeat until --tokenizer-steps.")
    parser.add_argument("--ar-steps", type=int, default=300)
    parser.add_argument("--ar-epochs", type=int, default=1,
                        help="Passes over the windows; steps are capped by --ar-steps. Raise this for small datasets.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--mixed-precision", choices=("none", "bf16"), default="none")
    parser.add_argument("--save-every", type=int, default=None,
                        help="Checkpoint cadence in optimizer steps (None = every step).")
    parser.add_argument("--eval-every", type=int, default=None,
                        help="Validation cadence in optimizer steps (None = every step).")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=0,
                        help="Deterministic shuffle of the streaming file/window order (0 = file-major order).")
    parser.add_argument("--resume-path", type=str, default=None,
                        help="Checkpoint to resume from (weights/optimizer/scheduler/RNG/data cursor).")
    parser.add_argument("--allow-world-size-change", action="store_true",
                        help="Experimental: allow resume with a different world size.")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    rank, world_size, device = _init_distributed(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output_dir
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    streaming = args.tokenized_root is not None
    if streaming and args.train_shards:
        raise ValueError("--tokenized-root and --train-shards are mutually exclusive; use one data path")
    if streaming and args.val_shards:
        raise ValueError("--tokenized-root uses --val-tokenized-root for validation, not --val-shards")
    if not streaming and args.val_tokenized_root is not None:
        raise ValueError("--val-tokenized-root requires --tokenized-root")

    if streaming:
        _main_streaming(args, rank, world_size, device, out)
    else:
        if args.train_shards is None:
            parser.error("provide --train-shards (in-memory) or --tokenized-root (streaming)")
        _main_inmemory(args, rank, world_size, device, out)

    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
