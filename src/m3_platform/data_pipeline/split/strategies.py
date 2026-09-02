"""Split strategies.  ``by_days`` replicates the temporal split semantics of the
legacy driver: each split names days, and the split is the sorted list of
``events.npz`` shards found under those days (missing day dirs are an error).
"""

from __future__ import annotations

from pathlib import Path

from m3_platform.data_pipeline.split.registry import split_strategy


@split_strategy("by_days")
def by_days(shard_root: Path, days: list[str]) -> list[str]:
    paths: list[str] = []
    for day in days:
        day_dir = shard_root / day
        if not day_dir.exists():
            raise FileNotFoundError(f"{day_dir} missing; run the prepare stage first")
        paths.extend(sorted(str(p) for p in day_dir.glob("*/events.npz")))
    return paths
