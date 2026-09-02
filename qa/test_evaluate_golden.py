"""GPU-side evaluate equivalence gate against the frozen golden baseline.

Runs the orchestrator's train(released_baseline) + evaluate against shards
seeded from ``golden/small_repro`` and compares ``evaluation/evaluation.json``
to the frozen one with numeric tolerance.  Intended for the GPU server (the
rollout is the GPU-dependent stage); on CPU it still runs but is slow.

Usage (from the repo root, after ``pip install -e .``):

    python qa/test_evaluate_golden.py --output-root <新产物根>

The frozen golden embeds absolute machine paths for the released tokenizer /
AR checkpoint, so paths are compared by suffix, not by string replacement.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from m3_platform.data_pipeline.orchestrator import M3Pipeline
from m3_platform.runtime_config.pipeline_config import M3Config

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO / "golden" / "small_repro"
DEFAULT_SMOKE = Path("_smoke_eval")

RTOL = 1e-3
ATOL = 1e-6


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same_number(a: Any, b: Any) -> bool:
    fa, fb = float(a), float(b)
    if np.isnan(fa) and np.isnan(fb):
        return True
    return bool(np.isclose(fa, fb, rtol=RTOL, atol=ATOL))


def _same(rel: str, a: Any, b: Any, problems: list[str]) -> None:
    if _is_number(a) and _is_number(b):
        if not _same_number(a, b):
            problems.append(f"{rel}: {a} != {b} (rtol={RTOL})")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                problems.append(f"{rel}.{key}: missing on one side")
                continue
            _same(f"{rel}.{key}", a[key], b[key], problems)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{rel}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _same(f"{rel}[{i}]", x, y, problems)
        return
    if _is_number(a) or _is_number(b):
        if not (_is_number(a) and _is_number(b) and _same_number(a, b)):
            problems.append(f"{rel}: type/number mismatch {a!r} vs {b!r}")
        return
    if a != b:
        problems.append(f"{rel}: {a!r} != {b!r}")


def _cmp_config(rel: str, a: Any, b: Any, problems: list[str]) -> None:
    for key in ("shards", "prompt_tokens", "gen_tokens", "num_windows"):
        if a.get(key) != b.get(key):
            problems.append(f"{rel}.{key}: {a.get(key)!r} != {b.get(key)!r}")
    for key in ("tokenizer", "ar_checkpoint"):
        pa, pb = Path(str(a.get(key))), Path(str(b.get(key)))
        if pa.name != pb.name or pa.parent.name != pb.parent.name:
            problems.append(f"{rel}.{key}: suffix {pa.parent.name}/{pa.name} != {pb.parent.name}/{pb.name}")


def run_golden(output_root: Path) -> int:
    smoke = Path(output_root)
    os.chdir(REPO)
    if smoke.exists():
        shutil.rmtree(smoke)
    shutil.copytree(GOLDEN_DIR / "shards", smoke / "shards")

    config = M3Config.model_validate(
        json.loads((REPO / "configs" / "small_repro.json").read_text(encoding="utf-8"))
    )
    pipe = M3Pipeline(config, output_root=smoke)
    pipe.run_train()
    pipe.run_evaluate()

    golden = json.loads((GOLDEN_DIR / "evaluation" / "evaluation.json").read_text(encoding="utf-8"))
    smoke_eval = json.loads((smoke / "evaluation" / "evaluation.json").read_text(encoding="utf-8"))

    problems: list[str] = []
    _cmp_config("config", golden["config"], smoke_eval["config"], problems)
    _same("summary", golden["summary"], smoke_eval["summary"], problems)
    _same("windows", golden["windows"], smoke_eval["windows"], problems)
    if len(golden["plots"]) != len(smoke_eval["plots"]):
        problems.append(f"plots: count {len(golden['plots'])} != {len(smoke_eval['plots'])}")

    if problems:
        print("FAIL (" + str(len(problems)) + " differences):")
        for p in problems:
            print("  - " + p)
        return 1
    print("PASS: evaluate matches the frozen golden baseline (rtol=" + str(RTOL) + ").")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_SMOKE,
                        help="Where to stage the run (default: _smoke_eval).")
    args = parser.parse_args()
    return run_golden(args.output_root)


if __name__ == "__main__":
    raise SystemExit(main())
