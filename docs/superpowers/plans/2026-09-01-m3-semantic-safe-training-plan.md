# M3 Semantic-Safe Incremental Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add extensible, resumable monthly training support without changing M3's paper event semantics, original tokenizer/codebook, original checkpoints, or raw data.

**Architecture:** Keep three explicit boundaries: paper/M3 event semantics, the current proxy-data representation, and the matching engine's internal representation. Resolve window conditioning in a dataset/view layer first; use an explicit event adapter only at the matching-engine boundary if the audit proves the enumerations differ. Use deterministic, ordered data units and checkpoints that record both optimizer state and the exact data cursor.

**Tech Stack:** Python, NumPy, PyTorch, pytest, existing M3 tokenizer/LOB-prefix AR modules.

**Spec:** This plan implements the user-approved semantic-safety constraints stated in the conversation, including read-only audit, no raw-data mutation, explicit proxy/strict labeling, exact resume, validation-based best checkpoints, and configurable temporal splits.

## Global Constraints

- Do not modify model structure, tokenizer network structure, codebook, original checkpoints, loss definitions, or inference logic.
- Prefer the released tokenizer checkpoint at `model/tokenizer/base/best.pt`; once selected, its codebook is immutable during AR training.
- Treat original raw data as read-only; all derived data, logs, caches, and checkpoints use separate output paths.
- Do not infer `order_type=0/1/U` semantics without repository/source evidence.
- Do not change paper event encoding (`action=1 add, 0 cancel; side=0 ask, 1 bid`) merely to match local engine constants.
- Do not use random-seed reset as a substitute for a saved data cursor.
- `latest.pt` means most recent resumable state; `best.pt` is selected only by validation loss unless the original checkpoint logic proves a different rule.
- Train/validation/test date boundaries are configuration values, not hard-coded assumptions.
- Current data is labeled `proxy_events` until reliable add/cancel evidence exists.

---

### Task 1: Freeze and test the semantic contracts

**Files:**
- Modify: `model/vq_order_model/training/data.py`
- Modify: `model/vq_order_model/evaluation/matching_engine.py` only if an adapter boundary is added; do not change existing constants in this task.
- Create: `model/tests/test_semantic_contracts.py`
- Modify: `processed_m3_two_day/manifest.json` only in a later data regeneration task; never edit it during this contract task.

**Interfaces:**
- Produces `PaperEventEncoding` documentation/constants that state the paper encoding without silently changing existing consumers.
- Produces validation helpers that can report whether an array is `proxy_events` or has a declared strict encoding.

- [ ] **Step 1: Write failing tests** for paper event encoding, refusal to infer `order_type`, and preservation of `action=1`/`side=1` in proxy arrays.
- [ ] **Step 2: Run the focused tests** with `pytest model/tests/test_semantic_contracts.py -v`; confirm they fail because the contract helpers do not yet exist.
- [ ] **Step 3: Implement only contract metadata and validation helpers**, with no changes to model math, tokenizer behavior, or matching-engine constants.
- [ ] **Step 4: Run the focused tests** and then the existing evaluation tests; confirm all pass.
- [ ] **Step 5: Review the diff** to verify no event values are remapped by validation code.

### Task 2: Resolve window-level `initial_state` without copying it blindly

**Files:**
- Modify: `model/vq_order_model/training/data.py`
- Modify: `model/examples/train_model.py`
- Create: `model/tests/test_window_initial_state.py`
- Modify: `prepare_two_day_dataset.py` only after the source-time evidence in Step 3 proves which fields can be reconstructed.

**Interfaces:**
- `EventLOBWindowDataset(..., initial_state=...)` accepts either `[6]` file-level state or `[N,6]` window/event-aligned states only when the semantic mode is explicit.
- A file-level `[6]` state must not be silently broadcast to windows whose LOB snapshots vary over time.
- A window-level state provider, if derivable, returns `[num_windows, 6]` values aligned to each window's first-event LOB.

- [ ] **Step 1: Write failing tests** covering: (a) `[N,6]` state is selected at each window start; (b) `[6]` state is rejected for sliding windows by default; (c) an explicit file-level mode is accepted only for a single-window/full-file dataset.
- [ ] **Step 2: Run the focused tests** with `pytest model/tests/test_window_initial_state.py -v`; confirm the current dataset fails the intended semantic checks.
- [ ] **Step 3: Use existing source evidence** to decide whether window state can be rebuilt from the saved LOB plus event timestamp and open price. If event/Lob timestamps are not available in the NPZ, inspect the read-only raw quote/order files and define a separate derived sidecar; do not fabricate state values.
- [ ] **Step 4: Implement the smallest dataset-side state provider** that preserves the file-level `[6]` value as metadata and supplies a true window-aligned state only when all six fields are evidenced.
- [ ] **Step 5: Run the focused tests** and verify that later windows are not paired with the first-window state.
- [ ] **Step 6: Add a diagnostic error** that says strict window-level conditioning is unavailable when required source fields are missing; do not fall back to `np.repeat`.

### Task 3: Add an explicit matching-engine adapter only if the conflict is confirmed

**Files:**
- Create: `model/vq_order_model/evaluation/event_encoding.py`
- Modify: `model/vq_order_model/evaluation/matching_engine.py` only to call the adapter at its input boundary, preserving `ADD=0`, `CANCEL=1`, `BUY=0`, and `SELL=1` constants.
- Create: `model/tests/test_event_encoding_adapter.py`
- Modify: `model/vq_order_model/vq_tokenizer2/tokenizer.py` only if tests prove a conversion is incorrectly being applied before tokenizer encode/decode; default is no modification.

**Interfaces:**
- `paper_to_engine_event(event: Sequence[float]) -> np.ndarray` converts only at the engine boundary when the audit establishes a real enumeration mismatch.
- `engine_to_paper_event(event: Sequence[float]) -> np.ndarray` is provided only for round-trip tests and diagnostics.
- Tokenizer and AR training always consume/produce paper/M3 event encoding; the adapter must never run in training data preparation.

- [ ] **Step 1: Write failing tests** for explicit conversion of action and side, round-trip preservation, and rejection of undeclared encoding modes.
- [ ] **Step 2: Run the focused tests** with `pytest model/tests/test_event_encoding_adapter.py -v`; confirm failure before implementation.
- [ ] **Step 3: Re-check repository evidence** and implement the adapter only if the paper definitions and local engine constants are genuinely different. If evidence shows the local constants are already intended as paper semantics, implement no conversion and record that result.
- [ ] **Step 4: Run focused adapter and matching-engine tests**, including add/cancel and buy/sell replay cases.
- [ ] **Step 5: Verify tokenizer encode/decode paths do not import or invoke the engine adapter.

### Task 4: Audit and gate `delta_time_seconds`

**Files:**
- Create: `model/tests/test_time_feature_audit.py`
- Modify: `model/vq_order_model/training/data.py` only to expose diagnostics; do not alter values in this task.
- Modify: `model/examples/train_model.py` only to print or save diagnostics in the output directory.

**Interfaces:**
- `audit_time_feature(events, feature_clip) -> dict` reports quantiles, maximum, fraction outside author clip bounds, and possible trading-session gap candidates.
- No automatic unit conversion, clipping-bound replacement, or gap deletion is performed by the audit.

- [ ] **Step 1: Write failing tests** for the diagnostic output on synthetic intervals and for preserving the original event array.
- [ ] **Step 2: Run the focused tests** with `pytest model/tests/test_time_feature_audit.py -v`; confirm the diagnostic function is missing.
- [ ] **Step 3: Implement read-only diagnostics** that compare current values with the released tokenizer's `feature_clip` and separately report large intervals around known session boundaries when timestamp metadata exists.
- [ ] **Step 4: Run the diagnostics on a copied in-memory sample**, not by writing to raw or processed source files.
- [ ] **Step 5: Choose one explicit configuration after review:** preserve raw interval, apply a documented session-gap policy, or stop strict reproduction. Do not choose automatically in code.

### Task 5: Add resumable deterministic AR training

**Files:**
- Modify: `model/vq_order_model/training/ar_train.py`
- Modify: `model/examples/train_model.py`
- Create: `model/tests/test_ar_resume.py`
- Create: `model/tests/test_checkpoint_metadata.py`

**Interfaces:**
- `train_autoregressive(..., resume_path=None, save_every_steps=..., cursor=None, validation_dataloader=None, metadata=None)` restores model, optimizer, global step, and cursor when requested.
- Checkpoint fields include `ar_config`, `model_state_dict`, `optimizer_state_dict`, `global_step`, `current_month`, `data_cursor`, `rng_state`, `train_config`, `metrics`, and `format`.
- `latest.pt` is step-level resumable state; `monthly/YYYY-MM.pt` is a complete month-end state; `best.pt` is validation-loss based.

- [ ] **Step 1: Write failing tests** for restoring `global_step`, optimizer state, month, file index, batch index, and RNG state.
- [ ] **Step 2: Run the focused tests** with `pytest model/tests/test_ar_resume.py model/tests/test_checkpoint_metadata.py -v`; confirm current training starts at step zero and lacks cursor metadata.
- [ ] **Step 3: Implement checkpoint load/save helpers** without changing model structure or loss computation.
- [ ] **Step 4: Replace shuffled training order with a deterministic ordered iterable** for monthly stages; save cursor after each configured step interval.
- [ ] **Step 5: Add validation-only best selection**; if no validation iterable is supplied, do not create a misleading `best.pt`.
- [ ] **Step 6: Run the focused tests** and verify an interrupted synthetic run resumes at the next batch rather than replaying prior batches.

### Task 6: Parameterize data preparation and produce a separate derived dataset

**Files:**
- Modify: `prepare_two_day_dataset.py`
- Create: `qa/test_prepare_dataset_config.py`
- Modify: `processed_m3_two_day/manifest.json` only when the user explicitly requests regeneration into a new output directory.

**Interfaces:**
- CLI options: `--source-root`, `--days`, `--constituents`, `--output`, `--overwrite`, `--resume`, and `--event-mode {proxy_events,strict_events}`.
- Existing output files are skipped when their manifest record is complete; failed files are recorded separately.
- Raw source paths are never opened for writing.

- [ ] **Step 1: Write failing tests** for custom day lists, custom constituent files, isolated output, skip-completed behavior, and read-only source preservation.
- [ ] **Step 2: Run the focused tests** with `pytest qa/test_prepare_dataset_config.py -v`; confirm the current script has hard-coded paths and dates.
- [ ] **Step 3: Implement CLI/config parsing and deterministic processing order** without changing current proxy field values.
- [ ] **Step 4: Add manifest fields** for `event_mode`, source checksums/paths, processing status, and failure reasons in the new output directory.
- [ ] **Step 5: Run the focused tests** using temporary source/output directories only.

### Task 7: Two-day smoke verification

**Files:**
- Create: `qa/test_two_day_smoke.py`
- Create: `docs/superpowers/reports/2026-09-01-m3-smoke-report.md` only after tests pass.

**Interfaces:**
- Smoke run uses a tiny model and a small deterministic subset; it must not overwrite `model/tokenizer/base/best.pt`, `model/tiny/best.pt`, or raw/processed source data.
- Report distinguishes “pipeline runs” from “strict paper reproduction.”

- [ ] **Step 1: Verify source and output hashes/mtimes before the smoke run.**
- [ ] **Step 2: Run tokenizer loading and one AR training step against an isolated temporary output directory.**
- [ ] **Step 3: Interrupt and resume the synthetic/month stage; verify cursor continuity and checkpoint metadata.**
- [ ] **Step 4: Run the relevant pytest suite and inspect exit codes.**
- [ ] **Step 5: Verify source hashes/mtimes after the smoke run and write the report with explicit proxy limitations.**

## Plan self-review

- The two semantic blockers are handled before monthly resume work.
- No task changes model architecture, tokenizer architecture, codebook, loss, or inference behavior.
- `initial_state` is never repaired by blind broadcasting.
- `order_type` is never assigned undocumented meanings.
- Action/side conversion, if needed, is isolated to an explicit engine adapter.
- Time-gap behavior is audited before any policy is selected.
- Every implementation task has a failing test before production code.

