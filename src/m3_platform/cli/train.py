"""m3-train: train the VQ tokenizer and LOB-conditioned AR model.

Config-driven: the config's ``train`` section supplies hyperparameters and
CLI flags override individual fields.  The in-memory path derives its shards
from ``splits.train``/``splits.val``; ``--train-days``/``--val-days`` are a
convenience that overrides those splits.  Mode defaults (streaming batch=96/
lr=2e-4 vs in-memory batch=8/lr=3e-4) follow the legacy driver.
"""

from __future__ import annotations

from typing import Any, List, Optional

from m3_platform.cli._base import (
    add_config_args,
    add_override_args,
    cli_entry,
    collect_overrides,
    load_config,
)
from m3_platform.common.logging_utils import get_logger
from m3_platform.data_pipeline.orchestrator import M3Pipeline
from m3_platform.runtime_config.merger import Merger
from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.train_config import LR_SCHEDULES, MIXED_PRECISIONS, MODEL_SIZES

logger = get_logger(logger_name="m3_platform.cli.train")

_SPEC: List[tuple[str, str, dict[str, Any]]] = [
    ("tokenized_root", "tokenized-root", {"type": str, "help": "Pre-tokenized window root (streaming path)."}),
    ("val_tokenized_root", "val-tokenized-root", {"type": str, "help": "Streaming validation windows (optional)."}),
    ("tokenizer_checkpoint", "tokenizer-checkpoint", {"type": str, "help": "Existing tokenizer to reuse."}),
    ("released_ar_checkpoint", "released-ar-checkpoint", {"type": str, "help": "Author-released AR checkpoint (baseline mode)."}),
    ("model_size", "model-size", {"choices": MODEL_SIZES, "help": "Model size."}),
    ("window_size", "window-size", {"type": int, "help": "Window length in tokens."}),
    ("stride", "stride", {"type": int, "help": "Sliding-window stride (in-memory path)."}),
    ("batch_size", "batch-size", {"type": int, "help": "Batch size (default depends on mode)."}),
    ("tokenizer_steps", "tokenizer-steps", {"type": int, "help": "Tokenizer optimization steps."}),
    ("tokenizer_batch_size", "tokenizer-batch-size", {"type": int, "help": "Tokenizer batch size."}),
    ("tokenizer_epochs", "tokenizer-epochs", {"type": int, "help": "Tokenizer passes over the windows."}),
    ("ar_steps", "ar-steps", {"type": int, "help": "AR optimization steps."}),
    ("ar_epochs", "ar-epochs", {"type": int, "help": "AR passes over the windows."}),
    ("lr", "lr", {"type": float, "help": "Learning rate (default depends on mode)."}),
    ("weight_decay", "weight-decay", {"type": float, "help": "Weight decay."}),
    ("grad_accum_steps", "grad-accum-steps", {"type": int, "help": "Gradient accumulation steps."}),
    ("warmup_steps", "warmup-steps", {"type": int, "help": "LR warmup steps."}),
    ("lr_schedule", "lr-schedule", {"choices": LR_SCHEDULES, "help": "LR schedule: constant/cosine."}),
    ("mixed_precision", "mixed-precision", {"choices": MIXED_PRECISIONS, "help": "Mixed precision: none/bf16."}),
    ("save_every", "save-every", {"type": int, "help": "Checkpoint cadence in optimizer steps (None = every step)."}),
    ("eval_every", "eval-every", {"type": int, "help": "Validation cadence (None = every step)."}),
    ("gradient_checkpointing", "gradient-checkpointing", {"action": "store_true", "help": "Enable gradient checkpointing."}),
    ("shuffle_seed", "shuffle-seed", {"type": int, "help": "Streaming shuffle seed (0 = file order)."}),
    ("resume_path", "resume-path", {"type": str, "help": "Checkpoint to resume from."}),
    ("num_gpus", "num-gpus", {"type": int, "help": "GPU count (torchrun sets it automatically)."}),
    ("seed", "seed", {"type": int, "help": "Random seed."}),
]


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Train the VQ tokenizer and LOB-conditioned AR model.")
    add_config_args(parser)
    add_override_args(parser, _SPEC)
    parser.add_argument("--dataset", "--dataset-name", dest="dataset", default=None,
                        help="Dataset folder name under data/raw/<dataset>.")
    parser.add_argument("--train-days", nargs="+", default=None, help="Override splits.train (in-memory shards).")
    parser.add_argument("--val-days", nargs="+", default=None, help="Override splits.val (enables ar_best.pt).")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    config: M3Config = load_config(args.config)
    merger = Merger(config)
    merger.apply_overrides("train", collect_overrides(args, _SPEC))
    splits: dict[str, Any] = {}
    if args.train_days:
        splits["train"] = list(args.train_days)
    if args.val_days:
        splits["val"] = list(args.val_days)
    if splits:
        merger.apply_overrides("splits", splits)
    pipe = M3Pipeline(merger.config, output_root=args.output_root,
                      dataset_name=args.dataset)
    pipe.run_train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
