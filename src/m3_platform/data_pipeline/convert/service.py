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
    force: bool = False,
) -> DatasetManifest:
    """Prepare a dataset through the selected source adapter."""
    if source_format == "parquet":
        from .parquet import ParquetConverter
        return ParquetConverter().convert(source_root, output_root, days=days, codes=codes, overwrite=force)
    raise ValueError("wind_csv preparation is exposed through its CLI adapter; use M3Pipeline.run_prepare")


def convert(source_format: str, argv: list[str] | None = None) -> None:
    """Run the converter registered for ``source_format`` with ``argv``.

    ``argv`` matches the converter's own argparse (single authoritative parser);
    a source format maps to exactly one prepare implementation.
    """
    entry = get_converter(source_format)
    entry.func(argv)
