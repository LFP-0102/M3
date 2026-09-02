"""m3-report: (re)write the markdown pipeline report for an output root."""

from __future__ import annotations

from typing import Optional

from m3_platform.cli._base import add_config_args, cli_entry, load_config, make_pipeline


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Write the markdown reproduction report for an output root.")
    add_config_args(parser)
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    pipe = make_pipeline(load_config(args.config), args.output_root)
    pipe.write_report(elapsed_seconds=0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
