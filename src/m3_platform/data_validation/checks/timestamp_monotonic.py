"""Timestamp monotonicity check (legacy ``timestamps`` field, emitted only when >1 stamps)."""

from __future__ import annotations

import numpy as np

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("timestamp_monotonic", severity=CheckSeverity.ERROR)
def timestamp_monotonic(ctx: CheckContext) -> CheckResult:
    times = ctx.times
    if times is not None and times.size > 1:
        raw = times.astype(np.int64)
        h = raw // 10_000_000
        m = (raw // 100_000) % 100
        s = (raw // 1000) % 100
        ms = raw % 1000
        seconds = h * 3600.0 + m * 60.0 + s + ms / 1000.0
        monotonic = bool(np.all(np.diff(seconds) >= 0))
        return CheckResult(
            passed=monotonic,
            message="timestamps monotonic" if monotonic else "timestamps decrease",
            flags={},
            details={
                "timestamps": {
                    "count": int(times.size),
                    "monotonic": monotonic,
                    "gap_max_seconds": float(np.max(np.diff(seconds))),
                }
            },
        )
    return CheckResult(passed=True, message="no timestamps to check", flags={}, details={})
