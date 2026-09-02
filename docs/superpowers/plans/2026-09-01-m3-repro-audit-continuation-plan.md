# M3 Reproduction Audit Continuation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue the existing small M3 reproduction, add a read-only audit stage, and make preparation/evaluation reusable for larger date and stock sets without changing model or paper event semantics.

**Architecture:** Keep raw Wind CSVs and released checkpoints read-only. Reuse the existing `repro` pipeline, adding audit helpers at the shard/manifest boundary, explicit `proxy_events` labeling, and completion-aware stage orchestration. Preserve paper encoding (`action=1 add/0 cancel`, `side=1 bid/0 ask`) and only report engine conversion at the replay boundary.

**Tech Stack:** Python, NumPy, PyTorch, existing M3 modules, unittest/pytest-compatible tests, Markdown/JSON reports.

**Spec:** `docs/superpowers/plans/2026-09-01-m3-semantic-safe-training-plan.md`

## Global Constraints

- Raw source files and released tokenizer/checkpoints are never overwritten.
- Existing model/tokenizer architecture, codebook, loss, and inference behavior remain unchanged.
- Current derived events are labeled `proxy_events` unless add/cancel evidence is complete.
- Audit code is read-only: it reports anomalies and never silently clips, imputes, remaps, or deletes events.
- Any completion claim is backed by a fresh command with exit status and summarized output.

---

### Task 1: Add shard audit and explicit event-mode metadata

**Files:**
- Create: `repro/audit.py`
- Modify: `repro/prepare.py`
- Modify: `repro/run_all.py`
- Create: `qa/test_repro_audit.py`

**Interfaces:**
- `audit_shard(path: Path, *, feature_clip: Path | None = None) -> dict` returns counts, finite checks, time quantiles, LOB coverage, cancellation matching, and degradation flags without mutating arrays.
- `audit_manifest(manifest_path: Path, *, feature_clip: Path | None = None) -> dict` aggregates shard audits.
- Manifest records include `event_mode: "proxy_events"` and a `semantic_notes` field.

- [ ] Write failing tests for finite/non-finite detection, constant-mid degradation, and preservation of loaded events.
- [ ] Run the focused test and confirm the audit API is missing.
- [ ] Implement the minimal audit functions and metadata fields.
- [ ] Run focused tests and verify JSON-serializable output.

### Task 2: Make stage continuation completion-aware

**Files:**
- Modify: `repro/run_all.py`
- Modify: `repro/README.md`
- Create: `qa/test_run_all_resume.py`

**Interfaces:**
- `run_all.py --stage audit` writes `<output_root>/audit/audit.json` and `audit.md`.
- Existing stage outputs are reused only when required files exist; `--force` explicitly reruns the selected stage.
- Report includes audit status, proxy/strict label, and degenerate-window warnings.

- [ ] Write failing tests for stage selection and missing-output detection.
- [ ] Run the focused test to observe the failure.
- [ ] Implement audit stage and completion checks while preserving current CLI options.
- [ ] Update README with full-data/other-stock examples and audit interpretation.
- [ ] Run focused tests.

### Task 3: Run and validate the existing two-day reproduction

**Files:**
- Create: `docs/superpowers/reports/2026-09-01-m3-small-repro-audit.md`
- Modify only derived outputs under: `repro/outputs/small_repro/`

- [ ] Verify source and released-checkpoint mtimes/hashes before execution.
- [ ] Run the audit stage against existing shards and checkpoints.
- [ ] Run only missing reproduction stages, or rerun with an isolated output if an artifact is incomplete.
- [ ] Inspect evaluation warnings and metrics for constant mid, NaN spread, all-add generation, and low window count.
- [ ] Write a report separating “pipeline completed” from “strict paper reproduction,” with concrete audit findings and recommended fixes.
- [ ] Verify source/checkpoint mtimes/hashes after execution and run the full available test command.

### Task 4: Document extensibility and audit corrections

**Files:**
- Modify: `repro/README.md`
- Modify: `repro/configs/small_repro.json` only if a new explicit field is required

- [ ] Document `event_mode`, temporal split rules, `--stage audit`, and isolated output roots.
- [ ] Document that add/cancel evidence is SZSE-specific and must be revalidated for other vendors/exchanges.
- [ ] Document minimum evaluation gates: non-constant mid windows, finite spread statistics, and explicit sample-size reporting.
- [ ] Run a final smoke command using the documented invocation.

