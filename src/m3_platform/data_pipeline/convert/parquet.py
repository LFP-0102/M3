"""Validation/copy converter for canonical Parquet datasets."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

from m3_platform.data_pipeline.contract import DatasetManifest, PartitionRecord
from m3_platform.data_pipeline.hashing import compute_dataset_content_hash
from m3_platform.data_pipeline.parquet_io import ParquetDatasetReader
from .errors import PreparationError


class ParquetConverter:
    def convert(
        self,
        source_root: Path,
        output_root: Path,
        *,
        days: Sequence[str] | None = None,
        codes: Sequence[str] | None = None,
        event_mode: str | None = None,
        overwrite: bool = False,
    ) -> DatasetManifest:
        source_root, output_root = Path(source_root), Path(output_root)
        src_events = source_root / "events"
        if not src_events.exists():
            src_events = source_root
        requested = {(str(d), str(c).upper()) for d in (days or []) for c in (codes or [])}
        files = sorted(src_events.rglob("*.parquet"))
        selected: list[Path] = []
        for path in files:
            rel = path.relative_to(src_events).as_posix()
            parts = rel.split("/")
            day = next((p.removeprefix("day=") for p in parts if p.startswith("day=")), None)
            code = next((p.removeprefix("code=") for p in parts if p.startswith("code=")), None)
            if requested and (day, code) not in requested:
                continue
            selected.append(path)
        if requested:
            present = set()
            for path in selected:
                parts = path.relative_to(src_events).parts
                day = next((p[4:] for p in parts if p.startswith("day=")), None)
                code = next((p[5:] for p in parts if p.startswith("code=")), None)
                present.add((day, code))
            missing = sorted(requested - present)
            if missing:
                raise PreparationError("missing required parquet partitions: " + ", ".join(f"{d}/{c}" for d, c in missing))
        if not selected:
            raise PreparationError(f"no parquet partitions found under {src_events}")

        source_manifest = {}
        manifest_path = source_root / "manifest.json"
        if manifest_path.exists():
            source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mode = event_mode or source_manifest.get("event_mode")
        if mode not in {"strict_events", "proxy_events"}:
            raise PreparationError("Parquet manifest must declare event_mode as strict_events or proxy_events")

        output_root.parent.mkdir(parents=True, exist_ok=True)
        staging_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=str(output_root.parent)))
        records: list[PartitionRecord] = []
        errors: list[str] = []
        try:
            for src in selected:
                rel = (Path("events") / src.relative_to(src_events)).as_posix()
                dst = staging_root / rel
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    list(ParquetDatasetReader(staging_root).iter_shards([rel]))
                    records.append(PartitionRecord(path=rel, size=dst.stat().st_size, sha256=None))
                except Exception as exc:
                    errors.append(f"{rel}: {exc}")
            if errors:
                raise PreparationError("invalid parquet partitions: " + "; ".join(errors))
            content_hash = compute_dataset_content_hash(staging_root, records)
            manifest = DatasetManifest(
                schema_version="m3.parquet.v1",
                event_mode=mode,
                paper_encoding=source_manifest.get("paper_encoding", {}),
                partitions=records,
                source={"format": "parquet", "source_root": str(source_root)},
            )
            payload = manifest.model_dump(mode="json", exclude_none=True)
            payload["manifest_hash"] = manifest.manifest_hash()
            payload["dataset_content_hash"] = content_hash
            (staging_root / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if output_root.exists():
                if not overwrite:
                    raise PreparationError(f"output exists (use --force): {output_root}")
                shutil.rmtree(output_root)
            staging_root.replace(output_root)
        except PreparationError:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise PreparationError(str(exc)) from exc
        return manifest
