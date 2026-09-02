"""m3-prepare: raw Wind CSVs -> paper-encoded event shards + manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from m3_platform.cli._base import (
    add_config_args,
    add_override_args,
    build_merged_pipeline,
    cli_entry,
    collect_overrides,
    load_config,
)
from m3_platform.runtime_config.prepare_config import GAP_POLICIES, SESSIONS

_SPEC: List[tuple[str, str, dict[str, Any]]] = [
    ("source_root", "source-root", {"type": str, "help": "Legacy raw data root (prefer --dataset-name)."}),
    ("dataset_root", "dataset-root", {"type": str, "help": "Legacy canonical dataset root (prefer --dataset-name)."}),
    ("source_format", "source-format", {"choices": ("wind_csv", "parquet", "csv", "excel", "jsonl"), "help": "Input format."}),
    ("constituents", "constituents", {"type": str, "help": "Constituent CSV (has a 'code' column)."}),
    ("max_events_per_shard", "max-events", {"type": int, "help": "Per-shard event cap (None = full day)."}),
    ("sessions", "sessions", {"choices": SESSIONS, "help": "Session filter: am/pm/both."}),
    ("gap_policy", "gap-policy", {"choices": GAP_POLICIES, "help": "Session-gap policy: reset/raw."}),
    ("price_scale", "price-scale", {"type": float, "help": "Price scale (int / scale = yuan)."}),
]


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(
        description="Prepare event shards from data/raw/<dataset> using an explicitly selected format."
    )
    add_config_args(parser, force=True)
    add_override_args(parser, _SPEC)
    parser.add_argument("--dataset", "--dataset-name", dest="dataset", required=False,
                        help="Dataset folder name under data/raw/<dataset>.")
    parser.add_argument("--format", dest="source_format", required=False,
                        choices=("wind_csv", "parquet", "csv", "excel", "jsonl"),
                        help="Input data format. Required with --dataset; no format is inferred.")
    parser.add_argument("--days", nargs="+", default=None,
                        help="Optional trading-day filter; otherwise discover days from the dataset.")
    parser.add_argument("--codes", nargs="+", default=None,
                        help="Optional stock-code filter; otherwise discover codes from the dataset.")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.dataset and not args.source_root and not args.dataset_root:
        raise ValueError("pass --dataset (preferred) or legacy --source-root/--dataset-root")
    if args.dataset and not args.source_format:
        raise ValueError("--format is required with --dataset; the data format is never inferred")
    overrides = collect_overrides(args, _SPEC)
    if args.days is not None:
        overrides["days"] = args.days
    if args.codes is not None:
        overrides["codes"] = args.codes
    pipe = build_merged_pipeline(load_config(args.config), "prepare", overrides, args.output_root,
                                 dataset_name=args.dataset,
                                 days=args.days, codes=args.codes, source_format=args.source_format)
    pipe.run_prepare(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
