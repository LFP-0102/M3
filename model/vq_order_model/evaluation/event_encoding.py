from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paper_to_engine_event(event: Sequence[float]) -> np.ndarray:
    """Convert paper/M3 enums to the local matching engine enums."""
    array = np.asarray(event, dtype=np.float32).copy()
    if array.shape != (5,):
        raise ValueError(f"event must have shape [5], got {array.shape}")
    # Paper: action 1=add/0=cancel, side 0=ask/1=bid.
    # Engine: action 0=add/1=cancel, side 0=buy/1=sell.
    array[3] = 1.0 - float(round(array[3]))
    array[4] = 1.0 - float(round(array[4]))
    return array


def engine_to_paper_event(event: Sequence[float]) -> np.ndarray:
    return paper_to_engine_event(event)

