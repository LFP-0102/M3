"""Feature-clip exceedance check (legacy ``feature_clip`` field, emitted only when a clip is supplied)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("clip_exceedance", severity=CheckSeverity.WARNING)
def clip_exceedance(ctx: CheckContext) -> CheckResult:
    feature_clip = ctx.feature_clip
    events = ctx.events if ctx.events is not None else np.empty((0, 5))
    if feature_clip is not None and Path(feature_clip).exists() and events.size:
        with np.load(feature_clip, allow_pickle=False) as clip:
            lower, upper = np.asarray(clip["lower"]), np.asarray(clip["upper"])
        outside = (events[:, :3] < lower) | (events[:, :3] > upper)
        outside_count = int(outside.sum())
        return CheckResult(
            passed=outside_count == 0,
            message=f"{outside_count} features outside tokenizer clip" if outside_count else "within tokenizer clip",
            flags={},
            details={"feature_clip": {"path": str(feature_clip), "outside_count": outside_count, "outside_rate": float(outside.mean())}},
        )
    return CheckResult(passed=True, message="no feature clip supplied", flags={}, details={})
