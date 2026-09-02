"""m3-gen-config: write an annotated YAML pipeline-config template."""

from __future__ import annotations

from typing import Optional

from m3_platform.cli._base import cli_entry, load_config
from m3_platform.common.paths import CONFIG_DIR, resolve


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Generate an annotated YAML pipeline config template.")
    parser.add_argument("--output", type=str, default=str(CONFIG_DIR / "small_repro.yaml"),
                        help="Output path (relative = repo root).")
    parser.add_argument("--base", type=str, default=None,
                        help="Seed the template from an existing config (.json/.yaml).")
    return parser


@cli_entry
def main(argv: Optional[list[str]] = None) -> int:
    from m3_platform.runtime_config.generator import generate_yaml

    args = _build_parser().parse_args(argv)
    config = load_config(args.base)
    path = resolve(args.output)
    generate_yaml(config, path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
