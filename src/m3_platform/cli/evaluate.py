"""m3-evaluate: roll out a trained AR model and compare generated vs real streams."""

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

_SPEC: List[tuple[str, str, dict[str, Any]]] = [
    ("num_windows", "num-windows", {"type": int, "help": "Number of evaluation windows."}),
    ("prompt_tokens", "prompt-tokens", {"type": int, "help": "Prompt length in tokens."}),
    ("gen_tokens", "gen-tokens", {"type": int, "help": "Generated tokens per window."}),
    ("temperature", "temperature", {"type": float, "help": "Sampling temperature."}),
    ("seed", "seed", {"type": int, "help": "Random seed."}),
]


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate AR rollouts against real event streams.")
    add_config_args(parser)
    add_override_args(parser, _SPEC)
    parser.add_argument("--dataset", "--dataset-name", dest="dataset", default=None,
                        help="Dataset folder name under data/raw/<dataset>.")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    pipe = build_merged_pipeline(load_config(args.config), "evaluate", collect_overrides(args, _SPEC), args.output_root,
                                 dataset_name=args.dataset)
    pipe.run_evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
