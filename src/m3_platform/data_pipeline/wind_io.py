"""Readers for the raw Wind CSV export used in this workspace.

Column layouts pinned for the SZSE export under ``<source_root>/<day>/<day>/<code>/``:

行情.csv      3=时间(HHMMSSmmm) 4=成交价 15=开盘价 16=前收盘
              17-26=申卖价1..10  27-36=申卖量1..10
              37-46=申买价1..10  47-56=申买量1..10
逐笔委托.csv  3=时间 4=委托编号 5=交易所委托号 6=委托类型 7=委托代码(B/S) 8=委托价格 9=委托数量
逐笔成交.csv  3=时间 4=成交编号 5=成交代码('0'=成交 'C'=撤单) 9=数量 10=叫卖序号 11=叫买序号

Vendor conventions verified against 20240102/000001.SZ:
- prices are integers in 1e-4 yuan (85000 -> 8.5000 yuan; the 20240102 limit-down
  price of 000001.SZ is 8.45 and appears as 84500);
- volumes are shares for SZSE (委托数量 100 == one 100-share lot);
- SZSE 逐笔委托 contains submitted orders only (委托类型 '0' limit, '1' market,
  'U' a rare zero-price special type); cancellations are reported in 逐笔成交
  with 成交代码 'C' and reference the original order through 叫卖序号/叫买序号
  == 逐笔委托.交易所委托号 (23509/23509 records matched on 000001.SZ 20240102).
"""

from __future__ import annotations

import bisect
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

QUOTE_TIME = 3
QUOTE_LAST = 4
QUOTE_OPEN = 15
QUOTE_PRE_CLOSE = 16
QUOTE_ASK_PRICE = 17
QUOTE_ASK_VOLUME = 27
QUOTE_BID_PRICE = 37
QUOTE_BID_VOLUME = 47
QUOTE_MIN_COLUMNS = 57

ORDER_TIME = 3
ORDER_WIND_SEQ = 4
ORDER_EXCHANGE_SEQ = 5
ORDER_TYPE = 6
ORDER_SIDE = 7
ORDER_PRICE = 8
ORDER_VOLUME = 9
ORDER_MIN_COLUMNS = 10

TRADE_TIME = 3
TRADE_CODE = 5
TRADE_VOLUME = 9
TRADE_ASK_SEQ = 10
TRADE_BID_SEQ = 11
TRADE_MIN_COLUMNS = 12

TRADE_CODE_CANCEL = "C"

#: 委托类型 values treated as submitted orders.  Anything else is counted as
#: skipped; the vendor dictionary for exotic codes has not been obtained.
ADD_ORDER_TYPES = frozenset({"0", "1"})


def parse_int(value: str) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


def hhmmssmmm_to_seconds(raw: int) -> float:
    milliseconds = raw % 1000
    seconds = (raw // 1000) % 100
    minutes = (raw // 100_000) % 100
    hours = raw // 10_000_000
    return hours * 3600.0 + minutes * 60.0 + seconds + milliseconds / 1000.0


def session_bounds(start: str, end: str) -> tuple[int, int]:
    """Convert 'HHMMSSmmm' strings to raw integer stamps (93000000 -> 09:30:00.000)."""

    return int(start), int(end)


def _rows(path: Path, minimum: int) -> Iterator[list[str]]:
    with path.open("r", encoding="gb18030", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # header
        for row in reader:
            if len(row) >= minimum:
                yield row


def make_lob(row: list[str], price_scale: float) -> np.ndarray:
    """Build a [2, 10, 2] (side=ask/bid, level, price/volume) tensor in yuan/shares."""

    lob = np.zeros((2, 10, 2), dtype=np.float32)
    for level in range(10):
        ask_price = parse_float(row[QUOTE_ASK_PRICE + level]) / price_scale
        ask_volume = parse_float(row[QUOTE_ASK_VOLUME + level])
        bid_price = parse_float(row[QUOTE_BID_PRICE + level]) / price_scale
        bid_volume = parse_float(row[QUOTE_BID_VOLUME + level])
        if ask_price > 0.0:
            lob[0, level, 0] = ask_price
            lob[0, level, 1] = max(ask_volume, 0.0)
        if bid_price > 0.0:
            lob[1, level, 0] = bid_price
            lob[1, level, 1] = max(bid_volume, 0.0)
    return lob


@dataclass(frozen=True)
class QuoteTable:
    times: list[int]
    lobs: np.ndarray  # [M, 2, 10, 2] float32
    open_price: float  # yuan; 0.0 when the file has no positive 开盘价

    def asof_index(self, timestamp: int, *, strictly_before: bool = True) -> int:
        """Index of the latest quote at (or strictly before, by default) ``timestamp``."""

        if strictly_before:
            index = bisect.bisect_left(self.times, timestamp) - 1
        else:
            index = bisect.bisect_right(self.times, timestamp) - 1
        return max(index, 0)


def read_quotes(path: Path, price_scale: float = 10_000.0) -> QuoteTable:
    times: list[int] = []
    lobs: list[np.ndarray] = []
    open_price = 0.0
    for row in _rows(path, QUOTE_MIN_COLUMNS):
        timestamp = parse_int(row[QUOTE_TIME])
        if timestamp is None:
            continue
        lob = make_lob(row, price_scale)
        if open_price <= 0.0:
            candidate = parse_float(row[QUOTE_OPEN]) / price_scale
            if candidate > 0.0:
                open_price = candidate
        times.append(timestamp)
        lobs.append(lob)
    if not times:
        raise ValueError(f"no usable quote rows in {path}")
    order = np.argsort(np.asarray(times), kind="stable")
    times_sorted = [times[i] for i in order]
    lobs_sorted = np.asarray(lobs, dtype=np.float32)[order]
    if open_price <= 0.0:
        # Fallback: first positive mid from any snapshot.
        asks = lobs_sorted[:, 0, :, 0]
        bids = lobs_sorted[:, 1, :, 0]
        for index in range(len(times_sorted)):
            ask = asks[index][asks[index] > 0]
            bid = bids[index][bids[index] > 0]
            if ask.size and bid.size:
                open_price = float(0.5 * (ask[0] + bid[0]))
                break
            if ask.size:
                open_price = float(ask[0])
                break
            if bid.size:
                open_price = float(bid[0])
                break
    return QuoteTable(times=times_sorted, lobs=lobs_sorted, open_price=float(open_price))


@dataclass(frozen=True)
class OrderRecord:
    time: int
    exchange_seq: str
    type_code: str
    side_code: str
    price_raw: float
    volume: float


def read_orders(path: Path) -> list[OrderRecord]:
    records: list[OrderRecord] = []
    for row in _rows(path, ORDER_MIN_COLUMNS):
        timestamp = parse_int(row[ORDER_TIME])
        if timestamp is None:
            continue
        records.append(
            OrderRecord(
                time=timestamp,
                exchange_seq=row[ORDER_EXCHANGE_SEQ].strip(),
                type_code=row[ORDER_TYPE].strip(),
                side_code=row[ORDER_SIDE].strip().upper(),
                price_raw=parse_float(row[ORDER_PRICE]),
                volume=parse_float(row[ORDER_VOLUME]),
            )
        )
    records.sort(key=lambda record: record.time)
    return records


@dataclass(frozen=True)
class TradeRecord:
    time: int
    exec_code: str
    volume: float
    ask_seq: str
    bid_seq: str


def read_trades(path: Path) -> list[TradeRecord]:
    records: list[TradeRecord] = []
    for row in _rows(path, TRADE_MIN_COLUMNS):
        timestamp = parse_int(row[TRADE_TIME])
        if timestamp is None:
            continue
        records.append(
            TradeRecord(
                time=timestamp,
                exec_code=row[TRADE_CODE].strip(),
                volume=parse_float(row[TRADE_VOLUME]),
                ask_seq=row[TRADE_ASK_SEQ].strip(),
                bid_seq=row[TRADE_BID_SEQ].strip(),
            )
        )
    records.sort(key=lambda record: record.time)
    return records
