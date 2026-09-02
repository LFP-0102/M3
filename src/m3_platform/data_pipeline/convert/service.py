"""Converter service: dispatch a prepare run by source format name."""

from __future__ import annotations

from m3_platform.data_pipeline.convert.registry import get_converter
from pathlib import Path
from typing import Literal, Sequence
from m3_platform.data_pipeline.contract import DatasetManifest


def prepare_dataset(
    source_format: Literal["wind_csv", "parquet"],
    source_root: Path,
    output_root: Path,
    *,
    days: Sequence[str] | None = None,
    codes: Sequence[str] | None = None,
    constituents: Path | None = None,
    force: bool = False,
) -> DatasetManifest:
    """Prepare a dataset through the selected source adapter."""
    if source_format == "parquet":
        from .parquet import ParquetConverter
        return ParquetConverter().convert(source_root, output_root, days=days, codes=codes, overwrite=force)
    if source_format == "wind_csv":
        from .wind_csv import main as wind_main
        import json
        argv = ["--source-root", str(source_root), "--days", *(days or []), "--output", str(output_root)]
        if codes:
            argv += ["--codes", *codes]
        elif constituents:
            argv += ["--constituents", str(constituents)]
        else:
            raise ValueError("wind_csv preparation requires codes or constituents")
        if force:
            argv.append("--overwrite")
        wind_main(argv)
        payload = json.loads((Path(output_root) / "manifest.json").read_text(encoding="utf-8"))
        payload.setdefault("event_mode", "proxy_events")
        return DatasetManifest.from_dict(payload)
    raise ValueError(f"unsupported source format: {source_format}")


def convert(source_format: str, argv: list[str] | None = None) -> None:
    """Run the converter registered for ``source_format`` with ``argv``.

    ``argv`` matches the converter's own argparse (single authoritative parser);
    a source format maps to exactly one prepare implementation.
    """
    entry = get_converter(source_format)
    entry.func(argv)
