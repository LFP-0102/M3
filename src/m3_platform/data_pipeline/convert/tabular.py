"""Generic CSV/Excel/JSONL -> canonical Parquet adapters."""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from m3_platform.data_pipeline.contract import DatasetManifest, DatasetMetadata
from m3_platform.data_pipeline.hashing import compute_dataset_content_hash
from m3_platform.data_pipeline.parquet_io import write_parquet_shard
from .errors import PreparationError
from .registry import converter


def load_tabular_records(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            delimiter = "\t" if suffix == ".tsv" else ","
            return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row must be an object: {path}")
                rows.append(value)
        return rows
    if suffix in {".xlsx", ".xls"}:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Excel input requires optional dependency 'openpyxl'") from exc
        frame = pd.read_excel(path)
        return frame.where(pd.notna(frame), None).to_dict("records")
    raise ValueError(f"unsupported tabular suffix: {suffix}")


def map_records(rows: Sequence[Mapping[str, Any]], mapping: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map vendor columns to canonical scalar fields; list mappings flatten arrays."""
    output: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for target, source in mapping.items():
            if isinstance(source, list):
                item[target] = [row.get(str(column)) for column in source]
            elif isinstance(source, int):
                item[target] = row.get(str(source))
            else:
                item[target] = row.get(str(source))
            if target in {"action", "side"} and item[target] is not None:
                item[target] = int(float(item[target]))
        output.append(item)
    return output


def _number(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc


class TabularConverter:
    def convert(self, source_root: Path, output_root: Path, *, mapping: Mapping[str, Any], event_mode: str = "strict_events", days: Sequence[str] | None = None, codes: Sequence[str] | None = None, overwrite: bool = False) -> DatasetManifest:
        source_root, output_root = Path(source_root), Path(output_root)
        files = sorted(p for p in source_root.rglob("*") if p.suffix.lower() in {".csv", ".tsv", ".jsonl", ".ndjson", ".xlsx", ".xls"})
        if not files:
            raise PreparationError(f"no tabular source files found under {source_root}")
        selected_days, selected_codes = {str(x) for x in (days or [])}, {str(x).upper() for x in (codes or [])}
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        required = {"day", "code", "times", "relative_open_price", "log_volume", "delta_time_seconds", "action", "side", "lob", "initial_state"}
        if not required.issubset(mapping):
            raise PreparationError("tabular mapping must define: " + ", ".join(sorted(required - set(mapping))))
        for path in files:
            try:
                grouped_rows = map_records(load_tabular_records(path), mapping)
                for row in grouped_rows:
                    day, code = str(row["day"]), str(row["code"]).upper()
                    if selected_days and day not in selected_days or selected_codes and code not in selected_codes:
                        continue
                    grouped[(day, code)].append(row)
            except Exception as exc:
                raise PreparationError(f"failed reading {path}: {exc}") from exc
        if not grouped:
            raise PreparationError("no tabular rows matched requested days/codes")
        staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=str(output_root.parent)))
        records = []
        try:
            for (day, code), rows in sorted(grouped.items()):
                events = np.asarray([[ _number(r[k], k) for k in ("relative_open_price", "log_volume", "delta_time_seconds", "action", "side") ] for r in rows], dtype=np.float32)
                lob = np.asarray([[_number(v, "lob") for v in r["lob"]] for r in rows], dtype=np.float32).reshape(len(rows), 2, 10, 2)
                initial = np.asarray([[_number(v, "initial_state") for v in r["initial_state"]] for r in rows], dtype=np.float32).reshape(len(rows), 6)
                times = np.asarray([int(_number(r["times"], "times")) for r in rows], dtype=np.int64)
                rel = Path("events") / f"day={day}" / f"code={code}" / "part-000.parquet"
                records.append(write_parquet_shard(staging / rel, {"events": events, "lob": lob, "initial_state": initial, "times": times}, DatasetMetadata(event_mode=event_mode)))
                records[-1] = records[-1].model_copy(update={"path": rel.as_posix()})
            content_hash = compute_dataset_content_hash(staging, records)
            manifest = DatasetManifest(event_mode=event_mode, partitions=records, source={"format": "tabular"})
            payload = manifest.model_dump(mode="json", exclude_none=True)
            payload["manifest_hash"] = manifest.manifest_hash(); payload["dataset_content_hash"] = content_hash
            (staging / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if output_root.exists():
                if not overwrite: raise PreparationError(f"output exists (use --force): {output_root}")
                shutil.rmtree(output_root)
            staging.replace(output_root)
            return manifest
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def _main_for_format(format_name: str, argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description=f"Convert {format_name} rows to canonical Parquet")
    parser.add_argument("--source-root", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True); parser.add_argument("--event-mode", choices=("strict_events", "proxy_events"), default="strict_events"); parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    raw = args.mapping.read_text(encoding="utf-8")
    if args.mapping.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        mapping = yaml.safe_load(raw)
    else:
        mapping = json.loads(raw)
    TabularConverter().convert(args.source_root, args.output, mapping=mapping, event_mode=args.event_mode, overwrite=args.overwrite)


@converter("csv")
def csv_main(argv: list[str] | None = None) -> None: _main_for_format("csv", argv)

@converter("excel")
def excel_main(argv: list[str] | None = None) -> None: _main_for_format("excel", argv)

@converter("jsonl")
def jsonl_main(argv: list[str] | None = None) -> None: _main_for_format("jsonl", argv)
