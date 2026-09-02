# Task 3 Report — Configuration and Preflight

## Implemented

- Added strict `DataConfig` for external dataset root, manifest, source format, and required `event_mode`.
- Added `DistributedConfig` with backend, expected world size, world-size compatibility flag, and output policy.
- Added `splits.strategy` (`time`/`random`). Full configs must explicitly set it; legacy `small_repro.json` retains the implicit `time` behavior.
- Added environment-variable path expansion via `expand_env_path` with fail-fast handling for unset variables.
- Added `PreflightReport.validate()` / `raise_for_errors()` covering split overlap/date partitions, manifest presence/schema, event mode, manifest/content hashes, requested partitions, checkpoints, and distributed world size.
- Integrated preflight into pipeline train/evaluate and exposed the `preflight` stage in `m3-run`.
- Added `configs/full_repro.yaml` enterprise template using external Parquet data, strict events, explicit time splits, and configurable multi-GPU execution.

## Verification

```text
tests/test_config_full_repro.py tests/test_preflight.py: 6 passed
tests/test_cli.py tests/test_run_resume.py: 14 passed
tests/test_config_full_repro.py tests/test_preflight.py tests/test_cli.py: 19 passed
```

## Concerns

- Full-data preflight intentionally requires canonical Parquet manifests and both hashes; legacy NPZ manifests remain accepted only when explicitly marked `legacy_npz`.
- `m3-run` with a full config validates the external manifest before prepare/train. Operators should point `data.manifest` at the source canonical manifest (or run prepare with an existing source manifest).
- Checkpoint URI/download handling is not implemented in this task; preflight validates local paths only.

## Review follow-up

- Resume checkpoints now expose world-size compatibility checks; changed world size requires the explicit experimental flag and emits a warning.
- Canonical manifests require `schema_version=m3.parquet.v1`, Parquet source format, hash validation, and mappable `day=YYYYMMDD` partition paths.
- Environment expansion failures are captured as preflight errors; relative dataset roots resolve against the repository root.
- Evaluate-only runs invoke preflight, including when an existing evaluation artifact would otherwise be skipped.
- Legacy NPZ manifests retain explicit `legacy_npz` compatibility while still checking event-mode mismatches.

## Environment expansion follow-up

- All path-bearing configuration fields now expand `${VAR}`/`$VAR` safely before pipeline construction: output roots, dataset/manifest paths, prepare inputs, constituents, tokenizer/checkpoint/resume paths, and tokenization checkpoints.
- Unset variables raise a clear Pydantic configuration error; no literal `${...}` directory is created.
- `M3Pipeline` also expands an explicit CLI output-root override as a final guard.
