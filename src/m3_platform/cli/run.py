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
    parser.add_argument("--stage", nargs="*", default=DEFAULT_STAGES,
                        help=f"Stages to run (default: {' '.join(DEFAULT_STAGES)}).")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    pipe = make_pipeline(load_config(args.config), args.output_root)
    pipe.run(stages=args.stage, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
