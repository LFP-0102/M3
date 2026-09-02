from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np

from .event_encoding import paper_to_engine_event


ADD = 0
CANCEL = 1
BUY = 0
SELL = 1


@dataclass(frozen=True)
class ReplayResult:
    mid_prices: np.ndarray
    snapshots: np.ndarray
    filled_volume: np.ndarray
    remaining_volume: np.ndarray
    event_times: np.ndarray


class MatchingEngine:
    """Aggregate-depth price-time replay engine described by the M3 paper."""

    def __init__(self, lob: np.ndarray, initial_state: np.ndarray, *, tick_size: float = 0.01, lot_size: float = 1.0) -> None:
        array = np.asarray(lob, dtype=np.float64)
        if array.shape != (2, 10, 2):
            raise ValueError(f"lob must have shape [2,10,2], got {array.shape}")
        state = np.asarray(initial_state, dtype=np.float64).reshape(-1)
        if state.size < 1:
            raise ValueError("initial_state must contain at least one value")
        if tick_size <= 0 or lot_size <= 0:
            raise ValueError("tick_size and lot_size must be positive")
        self.tick_size = float(tick_size)
        self.lot_size = float(lot_size)
        self.initial_state = state
        self.open_price = float(state[4] if state.size > 4 and np.isfinite(state[4]) and state[4] > 0 else state[0])
        if not np.isfinite(self.open_price) or self.open_price <= 0:
            self.open_price = 1.0
        self.asks: dict[float, float] = {}
        self.bids: dict[float, float] = {}
        # LOB tensors use the paper's [ask, bid] side order; event side ids use
        # BUY=0 and SELL=1.
        for lob_side, book in ((0, self.asks), (1, self.bids)):
            for price, volume in array[lob_side]:
                if np.isfinite(price) and price > 0 and np.isfinite(volume) and volume > 0:
                    book[self._price(price)] = float(volume)
        self.clock = 0.0

    def _price(self, price: float) -> float:
        return float(np.round(float(price) / self.tick_size) * self.tick_size)

    def _decode_event(self, event: tp.Sequence[float]) -> tuple[float, float, int, int, float]:
        if len(event) != 5:
            raise ValueError("events must have five features [relative_open_price, log_volume, delta_time, action, side]")
        relative_price, log_volume, delta_time, action, side = map(float, event)
        price = self._price(self.open_price * (1.0 + relative_price))
        volume = max(0.0, float(np.round(np.expm1(log_volume) / self.lot_size) * self.lot_size))
        return price, volume, int(round(action)), int(round(side)), max(0.0, delta_time)

    def _best_mid(self) -> float:
        best_bid = max(self.bids) if self.bids else np.nan
        best_ask = min(self.asks) if self.asks else np.nan
        if np.isfinite(best_bid) and np.isfinite(best_ask):
            return 0.5 * (best_bid + best_ask)
        return best_bid if np.isfinite(best_bid) else best_ask

    def _consume(self, book: dict[float, float], prices: tp.Iterable[float], residual: float) -> tuple[float, float]:
        filled = 0.0
        for price in list(prices):
            if residual <= 0:
                break
            available = book.get(price, 0.0)
            take = min(residual, available)
            filled += take
            residual -= take
            left = available - take
            if left <= 0:
                book.pop(price, None)
            else:
                book[price] = left
        return filled, residual

    def apply_event(self, event: tp.Sequence[float]) -> tuple[float, float]:
        price, volume, action, side, delta_time = self._decode_event(event)
        self.clock += delta_time
        if volume <= 0:
            return 0.0, 0.0
        if action == CANCEL:
            book = self.bids if side == BUY else self.asks
            removed = min(volume, book.get(price, 0.0))
            left = book.get(price, 0.0) - removed
            if left <= 0:
                book.pop(price, None)
            else:
                book[price] = left
            return 0.0, 0.0
        if action != ADD:
            raise ValueError(f"action must be ADD=0 or CANCEL=1, got {action}")
        if side == BUY:
            eligible = sorted([p for p in self.asks if p <= price])
            filled, residual = self._consume(self.asks, eligible, volume)
            if residual > 0:
                self.bids[price] = self.bids.get(price, 0.0) + residual
        else:
            eligible = sorted([p for p in self.bids if p >= price], reverse=True)
            filled, residual = self._consume(self.bids, eligible, volume)
            if residual > 0:
                self.asks[price] = self.asks.get(price, 0.0) + residual
        return filled, residual

    def snapshot(self) -> np.ndarray:
        output = np.zeros((2, 10, 2), dtype=np.float32)
        for i, price in enumerate(sorted(self.asks)[:10]):
            output[0, i] = (price, self.asks[price])
        for i, price in enumerate(sorted(self.bids, reverse=True)[:10]):
            output[1, i] = (price, self.bids[price])
        return output

    def replay(self, events: np.ndarray) -> ReplayResult:
        array = np.asarray(events, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 5:
            raise ValueError(f"events must have shape [N,5], got {array.shape}")
        mids, snapshots, filled, remaining, times = [], [], [], [], []
        for event in array:
            fill, left = self.apply_event(event)
            mids.append(self._best_mid())
            snapshots.append(self.snapshot())
            filled.append(fill)
            remaining.append(left)
            times.append(self.clock)
        return ReplayResult(np.asarray(mids, np.float32), np.asarray(snapshots, np.float32), np.asarray(filled, np.float32), np.asarray(remaining, np.float32), np.asarray(times, np.float32))

    def replay_paper_events(self, events: np.ndarray) -> ReplayResult:
        """Replay paper-encoded events through an explicit engine adapter."""
        array = np.asarray(events, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 5:
            raise ValueError(f"events must have shape [N,5], got {array.shape}")
        return self.replay(np.asarray([paper_to_engine_event(row) for row in array], dtype=np.float32))
