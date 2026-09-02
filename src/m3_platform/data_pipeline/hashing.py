"""Deterministic hashes for manifests and partition contents."""
from __future__ import annotations

import hashlib
from pathlib import Path
from collections.abc import Sequence
from .contract import PartitionRecord


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_content_hash(root: Path, partitions: Sequence[PartitionRecord]) -> str:
    """Hash sorted relative POSIX paths, actual sizes and file digests."""
    rows: list[str] = []
    for record in partitions:
        rel = Path(record.path).as_posix()
        path = root / Path(rel)
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(f"{rel}\t{path.stat().st_size}\t{_file_sha256(path)}\n")
    digest = hashlib.sha256()
    digest.update("".join(sorted(rows)).encode("utf-8"))
    return digest.hexdigest()

