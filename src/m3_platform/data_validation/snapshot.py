"""Snapshot builders: reconstruct the legacy audit report dict exactly.

``audit_shard`` / ``audit_manifest`` keep the exact output schema (same keys,
same ordering, same values) as the legacy ``repro/audit.py``; the per-shard
inspection is delegated to the registered checks, whose ``flags``/``details``
are merged back in the legacy key order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from m3_platform.data_validation.registry import CheckContext, ensure_loaded, get_check


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"min": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "max": float("nan")}
    return {
        "min": float(np.min(values)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def _shard_checks():
    ensure_loaded()
    from m3_platform.data_validation.registry import _REGISTRY

    return [entry for entry in _REGISTRY.values() if entry.name != "manifest_schema"]


def audit_shard(path: Path, *, feature_clip: Path | None = None) -> dict[str, Any]:
    """Inspect one NPZ shard without modifying any source or loaded array."""
    resolved = Path(path)
    with np.load(resolved, allow_pickle=False) as payload:
        required = {"events", "lob", "initial_state"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"{resolved} missing required arrays: {missing}")
        events = np.asarray(payload["events"], dtype=np.float32)
        lob = np.asarray(payload["lob"], dtype=np.float32)
        state = np.asarray(payload["initial_state"], dtype=np.float32)
        times = np.asarray(payload["times"], dtype=np.int64) if "times" in payload.files else None

    ctx = CheckContext(path=resolved, events=events, lob=lob, initial_state=state, times=times, feature_clip=feature_clip)
    result_flags: dict[str, Any] = {}
    result_details: dict[str, Any] = {}
    for entry in _shard_checks():
        result = entry.func(ctx)
        result_flags.update(result.flags)
        result_details.update(result.details)

    add_mask = events[:, 3] == 1 if events.ndim == 2 and events.shape[1] >= 4 else np.zeros(len(events), bool)
    deltas = events[:, 2] if events.ndim == 2 and events.shape[1] >= 3 else np.empty(0)
    report: dict[str, Any] = {
        "path": str(resolved),
        "event_mode": "proxy_events",
        "events": int(len(events)),
        "shapes": {"events": list(events.shape), "lob": list(lob.shape), "initial_state": list(state.shape)},
        "finite": result_details["finite"],
        "time": _quantiles(deltas),
        "lob": result_details["lob"],
        "events_summary": {
            "add_fraction": float(np.mean(add_mask)) if len(events) else 0.0,
            "cancel_fraction": float(np.mean(~add_mask)) if len(events) else 0.0,
            "buy_fraction_among_adds": float(np.mean(events[add_mask, 4])) if add_mask.any() else 0.0,
        },
        "flags": {
            "constant_mid": result_flags["constant_mid"],
            "non_finite": result_flags["non_finite"],
            "empty": len(events) == 0,
            "short_for_window": len(events) < 512,
        },
        "semantic_notes": "Prepared SZSE-derived stream; cancellations are linked from trade code C and must be revalidated for other vendors/exchanges.",
    }
    if "timestamps" in result_details:
        report["timestamps"] = result_details["timestamps"]
    if "feature_clip" in result_details:
        report["feature_clip"] = result_details["feature_clip"]
    return report


def audit_manifest(manifest_path: Path, *, feature_clip: Path | None = None) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = get_check("manifest_schema").func(CheckContext(manifest=manifest))
    if not schema.passed:
        raise ValueError(f"manifest schema check failed: {schema.message}")
    audits: list[dict[str, Any]] = []
    records = manifest.get("shards", [])
    if "partitions" in manifest:
        records = manifest.get("partitions", [])
    manifest_root = manifest_path.parent
    for record in records:
        output = record.get("output") or record.get("path")
        if "partitions" in manifest and output and not Path(output).is_absolute():
            output = str(manifest_root / output)
        if output and Path(output).exists():
            if Path(output).suffix.lower() == ".npz":
                audits.append(audit_shard(Path(output), feature_clip=feature_clip))
            else:
                audits.append({"path": str(Path(output)), "status": "unsupported_format"})
        else:
            audits.append({"day": record.get("day"), "code": record.get("code"), "status": record.get("status", "missing_output")})
    return {"manifest": str(manifest_path), "event_mode": manifest.get("event_mode", "proxy_events"), "shards": audits,
            "summary": {"shards": len(audits), "ok": sum(1 for item in audits if item.get("events", 0) > 0 and not item.get("flags", {}).get("non_finite", True)),
                        "degraded": sum(1 for item in audits if item.get("flags", {}).get("constant_mid", False))}}
