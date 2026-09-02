"""LOB shape check: the [2, 10, 2] structure and positive-price rates (legacy ``lob`` field)."""

from __future__ import annotations

import numpy as np

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("lob_shape", severity=CheckSeverity.ERROR)
def lob_shape(ctx: CheckContext) -> CheckResult:
    lob = ctx.lob if ctx.lob is not None else np.empty(0)
    lob_prices = lob[..., 0] if lob.ndim == 4 and lob.shape[-1] >= 1 else np.empty(0)
    valid_shape = bool(lob.ndim == 4 and lob.shape[1:] == (2, 10, 2))
    details = {
        "lob": {
            "valid_shape": valid_shape,
            "positive_best_ask_rate": float(np.mean(lob[:, 0, 0, 0] > 0)) if len(lob) else 0.0,
            "positive_best_bid_rate": float(np.mean(lob[:, 1, 0, 0] > 0)) if len(lob) else 0.0,
            "positive_price_rate": float(np.mean(lob_prices > 0)) if lob_prices.size else 0.0,
        }
    }
    return CheckResult(
        passed=valid_shape,
        message="lob shape matches [2, 10, 2]" if valid_shape else f"unexpected lob shape {lob.shape}",
        flags={},
        details=details,
    )
