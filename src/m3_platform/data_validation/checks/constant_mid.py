"""Constant-mid check: a window whose mid never moves is degenerate (legacy ``flags.constant_mid``)."""

from __future__ import annotations

import numpy as np

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("constant_mid", severity=CheckSeverity.WARNING)
def constant_mid(ctx: CheckContext) -> CheckResult:
    events = ctx.events if ctx.events is not None else np.empty((0, 5))
    lob = ctx.lob if ctx.lob is not None else np.empty((0, 2, 10, 2))
    state = ctx.initial_state if ctx.initial_state is not None else np.empty((0, 6))
    add_mask = events[:, 3] == 1 if events.ndim == 2 and events.shape[1] >= 4 else np.zeros(len(events), bool)
    valid_best = (
        lob.ndim == 4 and lob.shape[1:] == (2, 10, 2)
        and (lob[:, 0, 0, 0] > 0).any() and (lob[:, 1, 0, 0] > 0).any()
    )
    mids = None
    if state.ndim == 2 and state.shape[1] >= 1:
        mids = state[:, 0]
    elif valid_best:
        asks, bids = lob[:, 0, 0, 0], lob[:, 1, 0, 0]
        mids = np.where((asks > 0) & (bids > 0), (asks + bids) / 2.0, np.nan)
    is_constant = bool(mids is not None and len(mids) > 1 and np.isfinite(mids).all() and np.ptp(mids) == 0)
    return CheckResult(
        passed=not is_constant,
        message="constant mid detected" if is_constant else "mid varies",
        flags={"constant_mid": is_constant},
        details={},
    )
