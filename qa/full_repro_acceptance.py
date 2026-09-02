"""Lightweight acceptance gate; GPU/cluster stages are opt-in and explicit."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/small_repro.json"))
    p.add_argument("--output-root", type=Path)
    p.add_argument("--skip-run", action="store_true")
    args = p.parse_args()
    if not args.config.exists():
        raise SystemExit(f"config not found: {args.config}")
    cfg = json.loads(args.config.read_text()) if args.config.suffix == ".json" else None
    if cfg is not None and not args.skip_run:
        cmd = ["m3-run", "--config", str(args.config), "--stage", "prepare", "audit", "report"]
        if args.output_root: cmd += ["--output-root", str(args.output_root)]
        subprocess.run(cmd, check=True)
    print(json.dumps({"config": str(args.config), "pyarrow": _has("pyarrow"), "cuda": _cuda()}, indent=2))
    return 0

def _has(name: str) -> bool:
    try: __import__(name); return True
    except ImportError: return False

def _cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception: return False

if __name__ == "__main__":
    raise SystemExit(main())
