"""Build paper-encoded M3 event shards from the raw Wind CSV export.

Output per (day, code): ``<output>/<day>/<code>/events.npz`` with

    events        [N, 5]  float32  (relative_open_price, log1p(volume), delta_time_seconds,
                                     action, side)  -- PAPER encoding:
                                     action 1=add / 0=cancel, side 1=bid / 0=ask
    lob           [N, 2, 10, 2] float32 (side=ask/bid, level, price[yuan]/volume[shares])
    initial_state [N, 6]  float32  (mid, best_bid, best_ask, time_since_open,
                                   open_price, return_from_open)
    times         [N]     int64    raw HHMMSSmmm vendor stamps (audit/split use only)

Event stream composition (evidence documented in ``wind_io``):
- adds: every 逐笔委托 row with 委托类型 in {'0','1'} and positive price/volume;
- cancels: every 逐笔成交 row with 成交代码 'C', resolved through
  逐笔委托.交易所委托号 for the original order's side and price;
- both sources are merged by vendor timestamp; at identical milliseconds the
  order file is ranked before the trade file (an add precedes its own fill).

This module is intentionally vendor-agnostic beyond ``wind_io``: pass different
``--days/--codes/--source-root`` to reuse it for more stocks or full-history data.

Note: the manifest's ``cancel_linkage`` string intentionally still says
"see repro/wind_io.py" -- output strings are kept byte-identical for the
golden equivalence proof even after the legacy directory is retired.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from m3_platform.data_pipeline.contract import PartitionRecord
from m3_platform.data_pipeline.hashing import compute_dataset_content_hash
from m3_platform.data_pipeline.convert.errors import PreparationError

from m3_platform.data_pipeline.convert.registry import converter
from m3_platform.data_pipeline.wind_io import (
    ADD_ORDER_TYPES,
    TRADE_CODE_CANCEL,
    QuoteTable,
    hhmmssmmm_to_seconds,
    read_orders,
    read_quotes,
    read_trades,
)

#: Paper event encoding produced by this module.
PAPER_ENCODING = {
    "format": "paper_m3_v1",
    "features": ["relative_open_price", "log_volume", "delta_time_seconds", "action", "side"],
    "action": {"1": "add", "0": "cancel"},
    "side": {"1": "bid", "0": "ask"},
    "price_anchor": "daily open price (yuan)",
    "lob_side_order": ["ask", "bid"],
    "units": {"price": "yuan", "volume": "shares", "delta_time": "seconds"},
}

SESSIONS = {
    "am": ((93_000_000, 113_000_000),),
    "pm": ((130_000_000, 150_000_000),),
    "both": ((93_000_000, 113_000_000), (130_000_000, 150_000_000)),
}


def resolve_source_folder(source_root: Path, day: str, code: str) -> Path:
    """Resolve legacy ``day/day/code`` and dataset ``day/code`` layouts."""
    candidates = [source_root / day / day / code, source_root / day / code, source_root / code]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]

MORNING_OPEN = 93_000_000


def in_sessions(timestamp: int, sessions: tuple[tuple[int, int], ...]) -> bool:
    return any(lower <= timestamp <= upper for lower, upper in sessions)


def session_of(timestamp: int, sessions: tuple[tuple[int, int], ...]) -> int:
    for index, (lower, upper) in enumerate(sessions):
        if lower <= timestamp <= upper:
            return index
    return -1


def build_events(
    day: str,
    code: str,
    source_root: Path,
    *,
    price_scale: float = 10_000.0,
    max_events: int | None = None,
    sessions_key: str = "both",
    gap_policy: str = "reset",
) -> dict:
    """Compose the add/cancel stream for one (day, code) and return arrays + audit."""

    sessions = SESSIONS[sessions_key]
    folder = resolve_source_folder(source_root, day, code)
    order_path = folder / "逐笔委托.csv"
    trade_path = folder / "逐笔成交.csv"
    quote_path = folder / "行情.csv"
    missing = [str(p) for p in (order_path, quote_path) if not p.exists()]
    if missing:
        return {"day": day, "code": code, "status": "missing_source", "missing": missing}
    trade_path_exists = trade_path.exists()

    quotes: QuoteTable = read_quotes(quote_path, price_scale=price_scale)
    open_price = quotes.open_price
    if open_price <= 0.0:
        return {"day": day, "code": code, "status": "no_open_price"}

    orders = read_orders(order_path)
    order_by_seq = {record.exchange_seq: record for record in orders if record.exchange_seq}

    audit = {
        "order_rows": len(orders),
        "adds_kept": 0,
        "adds_skipped_type": 0,
        "adds_skipped_price_volume": 0,
        "cancel_rows": 0,
        "cancels_kept": 0,
        "cancels_unmatched": 0,
        "cancels_zero_volume": 0,
        "dropped_out_of_session": 0,
    }

    # Unified stream: (timestamp, source_rank, index, kind, payload)
    stream: list[tuple[int, int, int, str, object]] = []
    for index, record in enumerate(orders):
        if record.type_code in ADD_ORDER_TYPES:
            stream.append((record.time, 0, index, "add", record))
        else:
            audit["adds_skipped_type"] += 1
    if trade_path_exists:
        trades = read_trades(trade_path)
        for index, record in enumerate(trades):
            if record.exec_code == TRADE_CODE_CANCEL:
                stream.append((record.time, 1, index, "cancel", record))
    stream.sort(key=lambda item: (item[0], item[1], item[2]))

    events: list[list[float]] = []
    lobs: list[np.ndarray] = []
    states: list[list[float]] = []
    times: list[int] = []
    previous_seconds: float | None = None
    previous_session: int = -1

    for timestamp, _rank, _index, kind, payload in stream:
        if not in_sessions(timestamp, sessions):
            audit["dropped_out_of_session"] += 1
            continue
        if kind == "add":
            record = payload  # type: ignore[assignment]
            price = record.price_raw / price_scale
            volume = record.volume
            side_code = record.side_code
            if price <= 0.0 or volume <= 0.0 or side_code not in {"B", "S"}:
                audit["adds_skipped_price_volume"] += 1
                continue
            audit["adds_kept"] += 1
            action = 1.0
        else:
            cancel = payload  # type: ignore[assignment]
            audit["cancel_rows"] += 1
            original = None
            for ref in (cancel.bid_seq, cancel.ask_seq):
                if ref and ref not in {"", "0"} and ref in order_by_seq:
                    original = order_by_seq[ref]
                    break
            if original is None:
                audit["cancels_unmatched"] += 1
                continue
            if cancel.volume <= 0.0:
                audit["cancels_zero_volume"] += 1
                continue
            price = original.price_raw / price_scale
            volume = cancel.volume
            side_code = original.side_code
            if price <= 0.0 or side_code not in {"B", "S"}:
                audit["cancels_unmatched"] += 1
                continue
            audit["cancels_kept"] += 1
            action = 0.0

        seconds = hhmmssmmm_to_seconds(timestamp)
        current_session = session_of(timestamp, sessions)
        if gap_policy == "raw":
            delta = 0.0 if previous_seconds is None else max(0.0, seconds - previous_seconds)
        elif gap_policy == "reset":
            if current_session != previous_session:
                delta = 0.0  # first event of a session carries no intra-session gap
            else:
                delta = max(0.0, seconds - previous_seconds) if previous_seconds is not None else 0.0
        else:
            raise ValueError(f"unknown gap policy: {gap_policy}")
        previous_seconds = seconds
        previous_session = current_session

        quote_index = quotes.asof_index(timestamp, strictly_before=True)
        lob = quotes.lobs[quote_index]
        ask = float(lob[0, 0, 0])
        bid = float(lob[1, 0, 0])
        if ask > 0.0 and bid > 0.0:
            mid = 0.5 * (ask + bid)
        elif ask > 0.0:
            mid = ask
        elif bid > 0.0:
            mid = bid
        else:
            mid = open_price
        time_since_open = max(0.0, seconds - hhmmssmmm_to_seconds(MORNING_OPEN))
        relative_price = price / open_price - 1.0
        state = [
            mid,
            bid if bid > 0.0 else mid,
            ask if ask > 0.0 else mid,
            time_since_open,
            open_price,
            (mid - open_price) / open_price if open_price > 0.0 else 0.0,
        ]

        events.append([relative_price, math.log1p(volume), delta, action, 1.0 if side_code == "B" else 0.0])
        lobs.append(lob)
        states.append(state)
        times.append(timestamp)
        if max_events is not None and len(events) >= int(max_events):
            break

    if not events:
        return {"day": day, "code": code, "status": "empty", "audit": audit}

    event_array = np.asarray(events, dtype=np.float32)
    lob_array = np.asarray(lobs, dtype=np.float32)
    state_array = np.asarray(states, dtype=np.float32)
    time_array = np.asarray(times, dtype=np.int64)
    if not np.isfinite(event_array[:, :3]).all() or not np.isfinite(lob_array).all() or not np.isfinite(state_array).all():
        return {"day": day, "code": code, "status": "non_finite", "audit": audit}

    deltas = event_array[:, 2]
    relative = event_array[:, 0]
    audit_summary = {
        **audit,
        "delta_time_seconds": {
            "p50": float(np.quantile(deltas, 0.5)),
            "p95": float(np.quantile(deltas, 0.95)),
            "p99": float(np.quantile(deltas, 0.99)),
            "max": float(deltas.max()),
        },
        "relative_open_price": {
            "p0.5": float(np.quantile(relative, 0.005)),
            "p99.5": float(np.quantile(relative, 0.995)),
            "min": float(relative.min()),
            "max": float(relative.max()),
        },
        "add_fraction": float((event_array[:, 3] == 1).mean()),
        "buy_fraction_among_adds": float(event_array[event_array[:, 3] == 1][:, 4].mean()) if (event_array[:, 3] == 1).any() else 0.0,
    }
    return {
        "day": day,
        "code": code,
        "status": "ok",
        "open_price": float(open_price),
        "events": event_array,
        "lob": lob_array,
        "initial_state": state_array,
        "times": time_array,
        "audit": audit_summary,
    }


def load_codes(path: Path | None, codes: list[str] | None) -> list[str]:
    if codes:
        return sorted({c.strip().upper() for c in codes})
    if path is None:
        raise ValueError("either --codes or --constituents must be provided")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "code" not in (reader.fieldnames or []):
            raise ValueError("constituents file must contain a 'code' column")
        return sorted({row["code"].strip().upper() for row in reader if row.get("code")})


@converter("wind_csv")
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare paper-encoded M3 event shards from raw Wind CSVs.")
    parser.add_argument("--source-root", type=Path, required=True, help="Directory holding <day>/<day>/<code>/ CSV folders.")
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument("--codes", nargs="*", default=None)
    parser.add_argument("--constituents", type=Path, default=None, help="CSV with a 'code' column (alternative to --codes).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-events", type=int, default=None, help="Cap per (day, code); None keeps the full day.")
    parser.add_argument("--sessions", choices=tuple(SESSIONS), default="both")
    parser.add_argument("--gap-policy", choices=("reset", "raw"), default="reset",
                        help="reset: delta_time=0 at the first event of each session; raw: keep wall-clock gaps (lunch ~5400s).")
    parser.add_argument("--price-scale", type=float, default=10_000.0, help="Vendor price integers are divided by this to obtain yuan.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-fail", action="store_true", help="Fail without writing a success manifest when inputs are missing/invalid.")
    args = parser.parse_args(argv)

    codes = load_codes(args.constituents, args.codes)
    final_output = args.output
    staging_output = None
    if args.strict_fail:
        final_output.parent.mkdir(parents=True, exist_ok=True)
        staging_output = Path(tempfile.mkdtemp(prefix=f".{final_output.name}.", dir=str(final_output.parent)))
        args.output = staging_output
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "legacy_npz": True,
        "paper_encoding": PAPER_ENCODING,
        "event_mode": "proxy_events",
        "semantic_notes": "SZSE proxy stream: adds from 逐笔委托 types 0/1; cancels from 逐笔成交 code C linked by exchange order sequence.",
        "source_root": str(args.source_root),
        "days": list(args.days),
        "codes": codes,
        "sessions": args.sessions,
        "gap_policy": args.gap_policy,
        "price_scale": args.price_scale,
        "raw_source_read_only": True,
        "cancel_linkage": "逐笔成交 成交代码'C' -> 逐笔委托 交易所委托号 (see repro/wind_io.py)",
        "shards": [],
    }
    for day in args.days:
        for code in codes:
            destination = args.output / day / code / "events.npz"
            source_folder = resolve_source_folder(args.source_root, day, code)
            required_sources = [source_folder / "逐笔委托.csv", source_folder / "行情.csv"]
            missing_sources = [str(path) for path in required_sources if not path.exists()]
            if missing_sources:
                manifest["shards"].append({"day": day, "code": code, "status": "missing_source", "missing": missing_sources})
                continue
            if destination.exists() and not args.overwrite:
                with np.load(destination) as existing:
                    count = int(existing["events"].shape[0])
                manifest["shards"].append({"day": day, "code": code, "status": "skipped_existing", "events": count})
                continue
            try:
                result = build_events(
                    day,
                    code,
                    args.source_root,
                    price_scale=args.price_scale,
                    max_events=args.max_events,
                    sessions_key=args.sessions,
                    gap_policy=args.gap_policy,
                )
            except Exception as exc:
                manifest["shards"].append({"day": day, "code": code, "status": "invalid_source", "error": str(exc)})
                continue
            if result.get("status") != "ok":
                manifest["shards"].append({k: v for k, v in result.items() if k not in {"events", "lob", "initial_state", "times"}})
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                destination,
                events=result["events"],
                lob=result["lob"],
                initial_state=result["initial_state"],
                times=result["times"],
            )
            manifest["shards"].append(
                {
                    "day": day,
                    "code": code,
                    "status": "ok",
                    "events": int(result["events"].shape[0]),
                    "open_price": result["open_price"],
                    "audit": result["audit"],
                    "output": str(final_output / day / code / "events.npz") if staging_output is not None else str(destination),
                }
            )
    failures = [s for s in manifest["shards"] if s.get("status") in {"missing_source", "no_open_price", "empty", "non_finite", "invalid_source"}]
    if args.strict_fail and failures:
        if staging_output is not None:
            shutil.rmtree(staging_output, ignore_errors=True)
        raise PreparationError("preparation failed for required partitions: " + ", ".join(f"{s.get('day')}/{s.get('code')} ({s.get('status')})" for s in failures))
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if staging_output is not None:
        backup = None
        try:
            if final_output.exists():
                if not args.overwrite:
                    raise FileExistsError(f"output exists (use --overwrite): {final_output}")
                backup = final_output.with_name(final_output.name + ".backup")
                if backup.exists():
                    shutil.rmtree(backup)
                final_output.replace(backup)
            staging_output.replace(final_output)
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)
        except Exception:
            # Preserve an existing output when overwrite was refused before
            # the atomic swap.  Only remove ``final_output`` during rollback
            # if it replaced a backup and may contain a partial new result.
            if backup is not None and final_output.exists():
                shutil.rmtree(final_output, ignore_errors=True)
            if backup is not None and backup.exists() and not final_output.exists():
                backup.replace(final_output)
            if staging_output.exists():
                shutil.rmtree(staging_output, ignore_errors=True)
            raise
    reported_output = final_output if staging_output is not None else args.output
    print(json.dumps({"output": str(reported_output), "shards": manifest["shards"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
