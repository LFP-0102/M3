"""m3-run: run the configurable M3 pipeline end to end.

Mirrors the legacy ``repro/run_all.py`` driver: stage order and guards are
``prepare -> tokenize (only with train) -> train -> evaluate (skip existing
unless --force) -> audit -> report``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from m3_platform.cli._base import add_config_args, cli_entry, load_config, make_pipeline
from m3_platform.data_pipeline.orchestrator import DEFAULT_STAGES


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the configurable M3 reproduction pipeline.")
    add_config_args(parser, force=True)
    parser.add_argument("--dataset", "--dataset-name", dest="dataset", default=None,
                        help="Dataset folder name under data/raw/<dataset>. Required when prepare runs.")
    parser.add_argument("--format", "--source-format", dest="source_format", default=None,
                        choices=("wind_csv", "parquet", "csv", "excel", "jsonl"),
                        help="Input data format. Required when prepare runs; no format is inferred.")
    parser.add_argument("--days", nargs="+", default=None,
                        help="Optional trading-day filter; otherwise discover days from the dataset.")
    parser.add_argument("--codes", nargs="+", default=None,
                        help="Optional stock-code filter; otherwise discover codes from the dataset.")
    parser.add_argument("--stage", nargs="*", default=DEFAULT_STAGES,
                        help=f"Stages to run (default: {' '.join(DEFAULT_STAGES)}).")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if "prepare" in args.stage and not args.dataset:
        raise ValueError("--dataset is required when the prepare stage runs")
    if "prepare" in args.stage and not args.source_format:
        raise ValueError("--format is required when the prepare stage runs; the data format is never inferred")
    pipe = make_pipeline(load_config(args.config), args.output_root,
                         dataset_name=args.dataset, days=args.days, codes=args.codes,
                         source_format=args.source_format)
    pipe.run(stages=args.stage, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
