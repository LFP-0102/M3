"""Audit service: run the registered checks and write audit.json / audit.md.

The two files reproduce the legacy driver's output byte-for-byte (same JSON
serialization and the same markdown table), so ``audit/audit.json`` stays a
golden-compatible artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from m3_platform.data_validation.registry import ensure_loaded
from m3_platform.data_validation.snapshot import audit_manifest


def run_audit(
    manifest_path: Path,
    *,
    feature_clip: Optional[Path] = None,
    audit_dir: Optional[Path] = None,
    provenance: Any = None,
) -> dict[str, Any]:
    """Audit a prepare manifest; optionally persist audit.json and audit.md.

    Returns the same report dict ``audit_manifest`` produces (unchanged schema).
    """
    result = audit_manifest(manifest_path, feature_clip=feature_clip)
    if provenance is not None:
        data = getattr(provenance, "provenance", provenance)
        for key in ("event_mode", "manifest_hash", "dataset_content_hash", "git_revision", "world_size", "seed", "run_context_path"):
            if data.get(key) is not None:
                result[key] = data[key]
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "audit.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rows = ["# M3 只读数据审计\n", f"- event_mode: `{result['event_mode']}`", "", "| 分片 | 事件数 | 常数 mid | 非有限值 |", "|---|---:|:---:|:---:|"]
        for item in result["shards"]:
            rows.append(f"| {Path(item.get('path', item.get('code', 'unknown'))).parent.name if item.get('path') else item.get('code','-')} | {item.get('events','-')} | {item.get('flags',{}).get('constant_mid','-')} | {item.get('flags',{}).get('non_finite','-')} |")
        (audit_dir / "audit.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return result


def check_summaries() -> list[dict[str, str]]:
    """Metadata for ``m3-validate``: every registered check and its severity."""
    ensure_loaded()
    from m3_platform.data_validation.registry import _REGISTRY

    return [{"name": entry.name, "severity": entry.severity.value} for entry in sorted(_REGISTRY.values(), key=lambda e: e.name)]
