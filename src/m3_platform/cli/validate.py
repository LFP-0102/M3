"""m3-validate: audit the prepared shards (read-only data checks)."""

from __future__ import annotations

from typing import Optional

from m3_platform.cli._base import add_config_args, cli_entry, load_config, make_pipeline


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Audit prepared shards with the registered checks.")
    add_config_args(parser)
    parser.add_argument("--list-checks", action="store_true", help="List registered checks and severities, then exit.")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list_checks:
        from m3_platform.data_validation.service import check_summaries
        for entry in check_summaries():
            print(f"{entry['severity']:<8} {entry['name']}")
        return 0
    pipe = make_pipeline(load_config(args.config), args.output_root)
    pipe.run_audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
