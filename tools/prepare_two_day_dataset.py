from __future__ import annotations

import csv
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np


SOURCE_ROOT = Path(r"C:\Users\刘赋平\Desktop\M3")
OUT_ROOT = SOURCE_ROOT / "data" / "processed" / "processed_m3_two_day"
DAYS = ["20240102", "20240103"]


def normalize_code(code: str) -> str:
    value = str(code).strip().lower()
    if "." in value:
        market, number = value.split(".", 1)
        market = market.upper()
        if market in {"SH", "SZ"}:
            return f"{number.zfill(6)}.{market}"
    if value.endswith(".XSHG"):
        return value[:-5].zfill(6) + ".SH"
    if value.endswith(".XSHE"):
        return value[:-5].zfill(6) + ".SZ"
    raise ValueError(f"unsupported security code: {code}")


def build_lob_from_quote_row(row: list[float | int | str]) -> np.ndarray:
    lob = np.zeros((2, 10, 2), dtype=np.float32)
    for level in range(10):
        lob[0, level] = [float(row[17 + level] or 0), float(row[27 + level] or 0)]
        lob[1, level] = [float(row[37 + level] or 0), float(row[47 + level] or 0)]
    return lob


def write_manifest(out_root: Path, manifest: dict) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def load_constituents(constituents_path: Path | None = None) -> list[str]:
    if constituents_path is not None:
        with constituents_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "code" not in (reader.fieldnames or []):
                raise ValueError("constituent file must contain a 'code' column")
            return sorted({normalize_code(row["code"]) for row in reader if row.get("code")})
    try:
        import baostock as bs
    except ImportError as exc:
        raise RuntimeError("baostock is required to query the fixed 2024-01 constituent lists") from exc
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        codes: dict[str, set[str]] = {"CSI300": set(), "CSI500": set()}
        for name, query in (("CSI300", bs.query_hs300_stocks), ("CSI500", bs.query_zz500_stocks)):
            result = query(date="2024-01-02")
            while result.next():
                row = result.get_row_data()
                codes[name].add(normalize_code(row[1]))
        return sorted(codes["CSI300"] | codes["CSI500"])
    finally:
        bs.logout()


def parse_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def read_quotes(path: Path) -> tuple[list[int], list[list[float | int | str]]]:
    times: list[int] = []
    rows: list[list[float | int | str]] = []
    with path.open("r", encoding="gbk", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for raw in reader:
            if len(raw) < 57:
                continue
            row: list[float | int | str] = raw
            times.append(int(raw[3] or 0))
            rows.append(row)
    return times, rows


def process_security(day: str, code: str, output_dir: Path, *, source_root: Path = SOURCE_ROOT, event_mode: str = "proxy_events", overwrite: bool = False) -> dict[str, int | str]:
    if event_mode != "proxy_events":
        raise ValueError("strict_events requires a verified add/cancel source mapping and is not available for this dataset")
    source = source_root / day / day / code
    destination = output_dir / day / code / "m3_proxy.npz"
    if destination.exists() and not overwrite:
        with np.load(destination, allow_pickle=False) as existing:
            count = int(existing["events"].shape[0])
        return {"code": code, "day": day, "status": "skipped_existing", "events": count}
    order_path = source / "逐笔委托.csv"
    quote_path = source / "行情.csv"
    if not order_path.exists() or not quote_path.exists():
        return {"code": code, "day": day, "status": "missing_source", "events": 0}

    quote_times, quote_rows = read_quotes(quote_path)
    qidx = 0
    current_lob = build_lob_from_quote_row(quote_rows[0]) if quote_rows else np.zeros((2, 10, 2), dtype=np.float32)
    events: list[list[float]] = []
    lobs: list[np.ndarray] = []
    order_types: list[str] = []
    last_time: int | None = None
    open_price = 0.0
    initial_state = np.ones(6, dtype=np.float32)

    with order_path.open("r", encoding="gbk", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for raw in reader:
            if len(raw) < 10:
                continue
            timestamp = int(raw[3] or 0)
            while qidx + 1 < len(quote_times) and quote_times[qidx + 1] <= timestamp:
                qidx += 1
                current_lob = build_lob_from_quote_row(quote_rows[qidx])
            if open_price <= 0 and qidx < len(quote_rows):
                open_price = parse_float(str(quote_rows[qidx][15]))
            if open_price <= 0:
                open_price = parse_float(str(raw[8]))
            if len(events) == 0:
                best_ask = float(current_lob[0, 0, 0])
                best_bid = float(current_lob[1, 0, 0])
                mid = (best_ask + best_bid) / 2.0 if best_ask > 0 and best_bid > 0 else open_price
                time_since_open = max(timestamp - 92500000, 0) / 1000.0
                initial_state = np.asarray(
                    [mid, best_bid, best_ask, time_since_open, open_price, (mid - open_price) / open_price if open_price else 0.0],
                    dtype=np.float32,
                )
            price = parse_float(raw[8])
            volume = max(parse_float(raw[9]), 0.0)
            delta_seconds = 0.0 if last_time is None else max(timestamp - last_time, 0) / 1000.0
            side = 1.0 if raw[7].upper() == "B" else 0.0
            relative_price = 0.0 if open_price <= 0 else (price - open_price) / open_price
            # The source's 委托类型 is retained separately. It is not assumed to be add/cancel.
            # action_proxy=1 denotes an observed submitted order; no cancellation labels are fabricated.
            events.append([relative_price, math.log1p(volume), delta_seconds, 1.0, side])
            lobs.append(current_lob.copy())
            order_types.append(raw[6])
            last_time = timestamp

    if not events:
        return {"code": code, "day": day, "status": "empty", "events": 0}
    target = output_dir / day / code
    target.mkdir(parents=True, exist_ok=True)
    destination = target / "m3_proxy.npz"
    np.savez_compressed(
        destination,
        events=np.asarray(events, dtype=np.float32),
        lob=np.asarray(lobs, dtype=np.float32),
        order_type=np.asarray(order_types, dtype="U4"),
        initial_state=initial_state,
    )
    return {"code": code, "day": day, "status": "ok", "events": len(events)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare M3 proxy/strict event archives without modifying source data.")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--days", nargs="+", default=DAYS)
    parser.add_argument("--constituents", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=OUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--event-mode", choices=("proxy_events", "strict_events"), default="proxy_events")
    args = parser.parse_args(argv)
    codes = load_constituents(args.constituents)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "constituents_fixed.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["code", "index_membership", "source_date"])
        for code in codes:
            writer.writerow([code, "CSI300_or_CSI500", "fixed_input"])

    records: list[dict[str, int | str]] = []
    for day in args.days:
        for code in codes:
            records.append(process_security(day, code, args.output, source_root=args.source_root, event_mode=args.event_mode, overwrite=args.overwrite))
    write_manifest(
        args.output,
        {
            "source_root": str(args.source_root),
            "days": list(args.days),
            "constituent_count": len(codes),
            "event_mode": args.event_mode,
            "raw_source_read_only": True,
            "lob_alignment": "latest quote at or before each order timestamp; treated as event-level approximation",
            "action_policy": "action_proxy=1 for submitted order records; source 委托类型 retained; cancellations are not inferred",
            "price_scale": "raw source price units retained; relative_open_price=(price-open)/open",
            "time_scale": "source integer HHMMSSmmm interpreted as milliseconds; delta_time_seconds exported",
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
