"""Manifest schema guard: the manifest must be a dict with a list of dict shards.

A fail-fast structural check only; it never changes the emitted audit report
(which reproduces the legacy format exactly).  Anything the legacy audit could
read (shard records missing ``output`` are a normal missing-output case) passes.
"""

from __future__ import annotations

from m3_platform.data_validation.registry import CheckContext, CheckResult, CheckSeverity, check


@check("manifest_schema", severity=CheckSeverity.ERROR)
def manifest_schema(ctx: CheckContext) -> CheckResult:
    manifest = ctx.manifest
    if not isinstance(manifest, dict):
        return CheckResult(passed=False, message="manifest is not a JSON object", flags={}, details={})
    # Canonical Parquet manifests carry a strict contract. Legacy NPZ manifests
    # remain accepted only when explicitly marked (or when using historical
    # ``shards``-only output for backwards compatibility).
    if "partitions" in manifest:
        required = ("schema_version", "event_mode", "manifest_hash", "dataset_content_hash")
        missing = [key for key in required if key not in manifest]
        if missing:
            return CheckResult(passed=False, message=f"manifest missing required fields: {', '.join(missing)}", flags={}, details={})
        if manifest.get("event_mode") not in {"strict_events", "proxy_events"}:
            return CheckResult(passed=False, message="manifest.event_mode must be strict_events or proxy_events", flags={}, details={})
    if "partitions" not in manifest and "legacy_npz" not in manifest:
        return CheckResult(passed=False, message="legacy manifest must set legacy_npz=true", flags={}, details={})
    shards = manifest.get("shards", manifest.get("partitions", []))
    if not isinstance(shards, list):
        return CheckResult(passed=False, message="manifest.shards is not a list", flags={}, details={})
    for index, record in enumerate(shards):
        if not isinstance(record, dict):
            return CheckResult(passed=False, message=f"manifest.shards[{index}] is not an object", flags={}, details={})
    return CheckResult(passed=True, message=f"manifest schema valid ({len(shards)} shard records)", flags={}, details={})
