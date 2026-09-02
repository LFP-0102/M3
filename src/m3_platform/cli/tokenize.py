"""m3-tokenize: offline-tokenize prepared shards into streaming window files.

Tokenization follows the config's ``splits.train`` / ``splits.val`` day lists,
so a config file with a ``splits`` section is expected.  Use ``m3-run`` for the
full prepare -> train flow.
"""

from __future__ import annotations

from typing import Any, List, Optional

from m3_platform.cli._base import (
    add_config_args,
    add_override_args,
    build_merged_pipeline,
    cli_entry,
    collect_overrides,
    load_config,
)
from m3_platform.common.logging_utils import get_logger

logger = get_logger(logger_name="m3_platform.cli.tokenize")

_SPEC: List[tuple[str, str, dict[str, Any]]] = [
    ("tokenizer_checkpoint", "tokenizer", {"type": str, "help": "Tokenizer checkpoint (relative = repo root)."}),
    ("window_size", "window-size", {"type": int, "help": "Window length in tokens."}),
    ("stride", "stride", {"type": int, "help": "Sliding-window stride."}),
    ("batch_size", "batch-size", {"type": int, "help": "Tokenization batch size."}),
    ("device", "device", {"type": str, "help": "Tokenization device (cuda/cpu)."}),
]


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Offline-tokenize prepared shards into streaming windows.")
    add_config_args(parser, force=True)
    add_override_args(parser, _SPEC)
    parser.add_argument("--dataset", "--dataset-name", dest="dataset", default=None,
                        help="Dataset folder name under data/raw/<dataset>.")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    pipe = build_merged_pipeline(load_config(args.config), "tokenize", collect_overrides(args, _SPEC), args.output_root,
                                 dataset_name=args.dataset)
    tokenized_root = pipe.run_tokenize(force=args.force)
    if tokenized_root is None:
        logger.info("tokenize: no tokenize section configured (or empty splits); nothing to do. Use m3-run for the full flow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
