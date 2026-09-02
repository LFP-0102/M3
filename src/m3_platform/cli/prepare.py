"""m3-prepare: raw Wind CSVs -> paper-encoded event shards + manifest."""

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
from m3_platform.runtime_config.prepare_config import GAP_POLICIES, SESSIONS

_SPEC: List[tuple[str, str, dict[str, Any]]] = [
    ("source_root", "source-root", {"type": str, "help": "Raw data root (relative = repo root)."}),
    ("dataset_root", "dataset-root", {"type": str, "help": "Canonical Parquet dataset root."}),
    ("source_format", "source-format", {"choices": ("wind_csv", "parquet", "csv", "excel", "jsonl"), "help": "Input format."}),
    ("days", "days", {"type": str, "nargs": "+", "help": "Trading days (YYYYMMDD)."}),
    ("codes", "codes", {"type": str, "nargs": "+", "help": "Stock codes, e.g. 000001.SZ."}),
    ("constituents", "constituents", {"type": str, "help": "Constituent CSV (has a 'code' column)."}),
    ("max_events_per_shard", "max-events", {"type": int, "help": "Per-shard event cap (None = full day)."}),
    ("sessions", "sessions", {"choices": SESSIONS, "help": "Session filter: am/pm/both."}),
    ("gap_policy", "gap-policy", {"choices": GAP_POLICIES, "help": "Session-gap policy: reset/raw."}),
    ("price_scale", "price-scale", {"type": float, "help": "Price scale (int / scale = yuan)."}),
]


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Prepare paper-encoded event shards from raw Wind CSVs.")
    add_config_args(parser, force=True)
    add_override_args(parser, _SPEC)
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    pipe = build_merged_pipeline(load_config(args.config), "prepare", collect_overrides(args, _SPEC), args.output_root)
    pipe.run_prepare(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
