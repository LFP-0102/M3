"""Finiteness check: every loaded array must be all-finite (legacy ``finite`` field)."""

from __future__ import annotations

import numpy as np

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("finiteness", severity=CheckSeverity.ERROR)
def finiteness(ctx: CheckContext) -> CheckResult:
    events = ctx.events if ctx.events is not None else np.empty(0)
    lob = ctx.lob if ctx.lob is not None else np.empty(0)
    state = ctx.initial_state if ctx.initial_state is not None else np.empty(0)
    finite = {
        "events": bool(np.isfinite(events).all()),
        "lob": bool(np.isfinite(lob).all()),
        "initial_state": bool(np.isfinite(state).all()),
        "times": bool(ctx.times is None or np.isfinite(ctx.times).all()),
    }
    return CheckResult(
        passed=all(finite.values()),
        message="non-finite values found" if not all(finite.values()) else "all finite",
        flags={"non_finite": not all(finite.values())},
        details={"finite": finite},
    )
