"""Split service: turn the configured temporal splits into shard path lists.

Mirrors the legacy driver exactly: only non-empty day lists are materialized
(an empty split contributes no shards and never raises), and the per-split
paths come from ``by_days``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from m3_platform.data_pipeline.split import strategies  # noqa: F401  (registers "by_days")
from m3_platform.data_pipeline.split.registry import get_split_strategy
from m3_platform.runtime_config.splits_config import SplitsConfig


def split_shards(splits: SplitsConfig, shard_root: Path) -> Dict[str, List[str]]:
    strategy = get_split_strategy("by_days").func
    result: Dict[str, List[str]] = {}
    for split_name in ("train", "val", "test"):
        days = getattr(splits, split_name)
        if not days:
            continue
        result[split_name] = strategy(shard_root, days)
    return result
