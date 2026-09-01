# 完整数据与多卡服务器复现实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留本机小规模 smoke reproduction 的同时，增加 Parquet 标准数据层、严格 preflight、torchrun/Slurm 多卡训练、可审计制品和企业级交付文档。

**Architecture:** Wind CSV 仅作为导入适配器，统一转换为按日/股票分区的 Parquet 数据集；训练、评估和审计通过统一 reader 消费该契约。配置显式声明数据、时间切分、事件模式和外部制品；训练服务统一处理单卡与 torchrun 多卡，rank-zero 写共享制品，checkpoint 默认要求恢复时 world-size 一致。

**Tech Stack:** Python 3.11+, PyTorch Distributed/DDP, torchrun, Slurm, Pydantic v2, PyArrow/Parquet, NumPy, pytest, Hatchling。

**Spec:** `docs/superpowers/specs/2026-09-02-full-data-distributed-reproduction-design.md`

## Global Constraints

- 原始 Wind/Parquet 数据不提交到 Git 仓库；代码必须支持外部数据根目录。
- `.pt` checkpoint 不作为源码包的一部分；通过外部路径或制品存储提供。
- `manifest_hash` 只对规范化 manifest 内容计算 SHA256；`dataset_content_hash` 对排序后的分区相对路径、文件大小和文件 SHA256 计算 SHA256。
- 时间切分必须显式声明 `split.strategy: time`；随机切分只允许显式 `strategy: random`，默认拒绝缺失策略。
- checkpoint 默认要求恢复时 `world_size` 与保存时一致；改变 world-size 必须显式启用实验性兼容模式。
- `manifest.event_mode` 是必填枚举（`strict_events` 或 `proxy_events`），读取器、训练、评估和报告只从 manifest 传播，不重新猜测。
- 缺失数据、schema 不匹配、checkpoint 不存在、hash 不一致均返回非零退出码。
- 保留 `configs/small_repro.json` 和现有 `m3-*` CLI 的兼容语义。

---

### Task 1: 建立数据契约、规范化 manifest 与双层 hash

**Files:**
- Create: `src/m3_platform/data_pipeline/contract.py`
- Create: `src/m3_platform/data_pipeline/hashing.py`
- Create: `src/m3_platform/data_pipeline/parquet_io.py`
- Modify: `src/m3_platform/data_validation/service.py`
- Modify: `src/m3_platform/data_validation/checks/manifest_schema.py`
- Test: `tests/test_data_contract.py`
- Test: `tests/test_manifest_hash.py`

**Interfaces:**
- `DatasetManifest.from_dict(data: dict) -> DatasetManifest`
- `DatasetManifest.to_canonical_json() -> str`
- `DatasetManifest.manifest_hash() -> str`
- `compute_dataset_content_hash(root: Path, partitions: Sequence[PartitionRecord]) -> str`
- `ParquetDatasetReader(root: Path).iter_shards(partitions: Sequence[str] | None = None) -> Iterator[dict[str, np.ndarray]]`
- `write_parquet_shard(path: Path, payload: Mapping[str, np.ndarray], metadata: DatasetMetadata) -> PartitionRecord`

- [ ] **Step 1: Write failing tests for required manifest fields and hash stability.**

  Create a fixture with `schema_version`, `event_mode`, `paper_encoding`, `partitions`, and `source`. Assert that omission of `event_mode` raises `pydantic.ValidationError`; assert that dictionary key order does not change `manifest_hash`; assert that changing one file byte changes `dataset_content_hash` while changing only manifest metadata changes `manifest_hash` but not file-content hash.

- [ ] **Step 2: Run the focused tests and verify they fail for the missing contract/hash APIs.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_data_contract.py tests/test_manifest_hash.py -q`
  Expected: collection or assertion failures showing the new contract/hash behavior is not implemented.

- [ ] **Step 3: Implement the canonical contract and hashing functions.**

  Use Pydantic models with `event_mode: Literal["strict_events", "proxy_events"]`; canonicalize JSON with sorted keys, compact separators, and UTF-8 encoding. For `dataset_content_hash`, sort partition records by relative POSIX path and hash the UTF-8 lines `<path>\t<size>\t<sha256>\n`; never hash absolute paths.

- [ ] **Step 4: Implement Parquet serialization and streaming reader.**

  Store one row per event with scalar columns `relative_open_price`, `log_volume`, `delta_time_seconds`, `action`, `side`, `times`, plus fixed-size list columns `lob` (40 float32 values in `[ask,bid,level,price_or_volume]` order) and `initial_state` (6 float32 values). Reconstruct the existing NumPy payload shapes exactly and reject row-count or fixed-list-length mismatches.

- [ ] **Step 5: Wire manifest schema validation to the existing audit registry.**

  Make `event_mode`, `schema_version`, `manifest_hash`, and `dataset_content_hash` required for the new format while accepting the legacy NPZ manifest only when it is explicitly marked `legacy_npz`.

- [ ] **Step 6: Run focused tests and commit.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_data_contract.py tests/test_manifest_hash.py tests/test_validation.py -q`
  Expected: all focused tests pass.
  Commit: `git add src/m3_platform/data_pipeline src/m3_platform/data_validation tests/test_data_contract.py tests/test_manifest_hash.py tests/test_validation.py && git commit -m "feat: add parquet data contract and dataset hashes"`

### Task 2: Add Wind CSV/Parquet preparation modes and strict failure semantics

**Files:**
- Modify: `src/m3_platform/data_pipeline/convert/registry.py`
- Modify: `src/m3_platform/data_pipeline/convert/service.py`
- Modify: `src/m3_platform/data_pipeline/convert/wind_csv.py`
- Create: `src/m3_platform/data_pipeline/convert/parquet.py`
- Modify: `src/m3_platform/cli/prepare.py`
- Modify: `src/m3_platform/data_pipeline/orchestrator.py`
- Test: `tests/test_prepare_parquet.py`
- Test: `tests/test_prepare_missing_source.py`

**Interfaces:**
- `prepare_dataset(source_format: Literal["wind_csv", "parquet"], source_root: Path, output_root: Path, ...) -> DatasetManifest`
- `ParquetConverter.convert(source_root: Path, output_root: Path, ...) -> DatasetManifest`
- `M3Pipeline.run_prepare(force: bool) -> Path` raises `PreparationError` when any required partition is missing or invalid.

- [ ] **Step 1: Write failing tests for both source formats and missing-source exit behavior.**

  Build a tiny fixture from the existing NPZ test payload. Test that `source_format=parquet` validates and copies it into the canonical partition layout; test that a missing requested day/code causes `m3-prepare` to return 1 and does not write a success manifest.

- [ ] **Step 2: Run the focused tests and verify the missing-source test fails.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_prepare_parquet.py tests/test_prepare_missing_source.py -q`
  Expected: failure because the CLI currently treats `missing_source` as a successful prepare.

- [ ] **Step 3: Add `--source-format wind_csv|parquet` and explicit `--dataset-root` plumbing.**

  Preserve the current Wind CSV defaults for `small_repro`; route Parquet input through the new converter and make the output manifest include `event_mode`, schema version, source format, and both hashes.

- [ ] **Step 4: Make preparation fail atomically on required-input errors.**

  Collect all requested partitions first; if any are missing, malformed, or invalid, raise a single `PreparationError` listing every partition and missing path. Write data and manifest to a temporary sibling directory and rename only after all partitions and hashes are complete.

- [ ] **Step 5: Run focused tests and commit.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_prepare_parquet.py tests/test_prepare_missing_source.py tests/test_prepare_two_day.py -q`
  Expected: all pass, including legacy Wind CSV fixture behavior.
  Commit: `git add src/m3_platform/data_pipeline/convert src/m3_platform/cli/prepare.py src/m3_platform/data_pipeline/orchestrator.py tests/test_prepare_parquet.py tests/test_prepare_missing_source.py && git commit -m "feat: support parquet preparation and fail-fast inputs"`

### Task 3: Make configuration and time splits explicit and preflightable

**Files:**
- Modify: `src/m3_platform/runtime_config/pipeline_config.py`
- Modify: `src/m3_platform/runtime_config/prepare_config.py`
- Modify: `src/m3_platform/runtime_config/splits_config.py`
- Create: `src/m3_platform/runtime_config/data_config.py`
- Create: `src/m3_platform/runtime_config/distributed_config.py`
- Create: `src/m3_platform/runtime_config/preflight.py`
- Modify: `src/m3_platform/cli/_base.py`
- Modify: `src/m3_platform/data_pipeline/orchestrator.py`
- Create: `configs/full_repro.yaml`
- Test: `tests/test_config_full_repro.py`
- Test: `tests/test_preflight.py`

**Interfaces:**
- `SplitConfig(strategy: Literal["time", "random"], train: list[str], val: list[str], test: list[str])`
- `PreflightReport.validate(config: M3Config, output_root: Path) -> PreflightReport`
- `PreflightReport.raise_for_errors() -> None`
- `expand_env_path(value: str) -> Path`

- [ ] **Step 1: Write failing tests for explicit split strategy, environment expansion, and missing artifacts.**

  Assert that `SplitsConfig` without `strategy` is rejected for full configuration; assert that `strategy="random"` is accepted only when explicitly present; assert that `${M3_DATA_ROOT}` expands; assert that a missing checkpoint or manifest produces a preflight error.

- [ ] **Step 2: Run focused tests and verify they fail.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_full_repro.py tests/test_preflight.py -q`
  Expected: failures for absent strategy/preflight APIs.

- [ ] **Step 3: Implement strict Pydantic configuration models.**

  Keep legacy JSON compatibility by assigning `strategy="time"` only for `small_repro.json`; require an explicit strategy in `full_repro.yaml`. Add `DataConfig` fields for `dataset_root`, `manifest`, `source_format`, and `event_mode`; add `DistributedConfig` fields for backend, expected world-size, resume compatibility flag, and output policy.

- [ ] **Step 4: Implement preflight and integrate it before train/evaluate.**

  Validate requested partitions, split overlap, manifest hashes, event mode, checkpoint paths, and distributed environment. `m3-run` must stop before later stages when preflight reports errors; warnings remain visible in the run metadata.

- [ ] **Step 5: Add the full-data YAML template and run tests.**

  The template must use external paths, `split.strategy: time`, `event_mode: strict_events`, no repository checkpoint path, and a configurable `world_size`. Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config_full_repro.py tests/test_preflight.py tests/test_cli.py -q`
  Expected: all pass.
  Commit: `git add src/m3_platform/runtime_config src/m3_platform/cli/_base.py src/m3_platform/data_pipeline/orchestrator.py configs/full_repro.yaml tests/test_config_full_repro.py tests/test_preflight.py && git commit -m "feat: add explicit full-data config and preflight"`

### Task 4: Route training/evaluation through the dataset reader and harden distributed resume

**Files:**
- Modify: `src/m3_platform/model_train/data.py`
- Modify: `src/m3_platform/model_train/dist.py`
- Modify: `src/m3_platform/model_train/service.py`
- Modify: `src/m3_platform/model_eval/service.py`
- Modify: `src/m3_platform/data_pipeline/tokenize.py`
- Modify: `model/vq_order_model/training/data.py`
- Test: `tests/test_distributed_resume_policy.py`
- Test: `tests/test_reader_training_integration.py`

**Interfaces:**
- `build_dataset_reader(config: DataConfig) -> IterableDataset`
- `capture_training_state(...) -> dict`
- `validate_resume_state(payload: Mapping[str, Any], current_world_size: int, allow_world_size_change: bool = False) -> None`
- `save_checkpoint_atomic(path: Path, payload: Mapping[str, Any], rank: int) -> None`

- [ ] **Step 1: Write failing tests for reader integration and world-size policy.**

  Feed a two-partition Parquet fixture into the existing tokenizer/AR data path and assert reconstructed tensors equal the NPZ fixture. Create a checkpoint with `world_size=2`; assert resume with 1 fails by default and succeeds only with `allow_world_size_change=True` while marking the run experimental.

- [ ] **Step 2: Run focused tests and verify the new policy fails before implementation.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_distributed_resume_policy.py tests/test_reader_training_integration.py -q`
  Expected: failures for missing reader/policy behavior.

- [ ] **Step 3: Implement streaming Parquet-backed datasets.**

  Reuse the existing window construction and clipping logic after converting each reader shard to the current NumPy payload contract. Never concatenate the complete dataset; only materialize one shard/window batch at a time. Preserve deterministic day/code/part ordering and apply rank/worker partitioning before shuffle.

- [ ] **Step 4: Extend checkpoint payloads and enforce rank-zero writes.**

  Record `world_size`, `rank`, data manifest hashes, schema version, event mode, sampler epoch/position, optimizer/scheduler/AMP state, Python/NumPy/Torch RNG and resolved configuration. Write via temporary file plus atomic replace on rank zero; synchronize with a barrier after successful replacement.

- [ ] **Step 5: Integrate train/evaluate/tokenize and run focused tests.**

  Route full-data runs through the reader while keeping NPZ fixture support for `small_repro`. Run: `.\.venv\Scripts\python.exe -m pytest tests/test_distributed_resume_policy.py tests/test_reader_training_integration.py tests/test_tokenize_streaming.py model/tests/test_ar_resume.py -q`
  Expected: all pass.
  Commit: `git add src/m3_platform/model_train src/m3_platform/model_eval src/m3_platform/data_pipeline/tokenize.py model/vq_order_model/training/data.py tests/test_distributed_resume_policy.py tests/test_reader_training_integration.py && git commit -m "feat: stream parquet data and enforce distributed resume"`

### Task 5: Propagate run provenance, event mode, and hash metadata into audit/report

**Files:**
- Modify: `src/m3_platform/common/run_context.py`
- Modify: `src/m3_platform/data_validation/service.py`
- Modify: `src/m3_platform/model_eval/report.py`
- Modify: `src/m3_platform/data_pipeline/orchestrator.py`
- Test: `tests/test_run_provenance.py`
- Test: `tests/test_report_event_mode.py`

**Interfaces:**
- `RunContext.capture(config: M3Config, dataset_manifest: DatasetManifest, output_root: Path) -> RunContext`
- `RunContext.write(output_root: Path) -> Path`
- `build_report(..., provenance: RunContext) -> Path`

- [ ] **Step 1: Write failing tests for provenance and event-mode propagation.**

  Assert that a run writes resolved config, git revision, Python/PyTorch/CUDA versions, world-size, `manifest_hash`, `dataset_content_hash`, seed, and `event_mode`; assert that a `proxy_events` run cannot produce a report labeled strict reproduction.

- [ ] **Step 2: Run focused tests and verify they fail.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_run_provenance.py tests/test_report_event_mode.py -q`
  Expected: failures for missing provenance fields.

- [ ] **Step 3: Implement run context capture and atomic metadata writes.**

  Capture `git rev-parse HEAD` when available, otherwise record `unknown`; capture package versions without requiring network access. Store `run_context.json` before train and reference it from audit/report.

- [ ] **Step 4: Update audit/report schemas and run tests.**

  Add both hashes and event mode to JSON/Markdown outputs; preserve legacy fields so existing golden tests remain valid. Run: `.\.venv\Scripts\python.exe -m pytest tests/test_run_provenance.py tests/test_report_event_mode.py tests/test_golden_cpu.py tests/test_validation.py -q`
  Expected: all pass.
  Commit: `git add src/m3_platform/common/run_context.py src/m3_platform/data_validation/service.py src/m3_platform/model_eval/report.py src/m3_platform/data_pipeline/orchestrator.py tests/test_run_provenance.py tests/test_report_event_mode.py && git commit -m "feat: record reproducibility provenance"`

### Task 6: Add torchrun and Slurm enterprise launch wrappers

**Files:**
- Modify: `scripts/train_server.sh`
- Create: `scripts/launch_torchrun.sh`
- Create: `scripts/submit_slurm.sh`
- Create: `scripts/slurm/m3_train.sbatch`
- Test: `tests/test_launch_scripts.py`
- Test: `tests/test_torchrun_smoke.py`

**Interfaces:**
- `scripts/launch_torchrun.sh --config PATH --nproc N -- [m3-train args]`
- `scripts/submit_slurm.sh --config PATH --gpus N --partition NAME -- [m3-train args]`

- [ ] **Step 1: Write failing shell/CPU tests for argument forwarding and world-size checks.**

  Use a fake `torchrun` executable to assert `--nproc_per_node`, config path, master address/port, and user arguments are forwarded. Validate that the Slurm wrapper emits `--gres=gpu:N`, `--nodes`, `--ntasks-per-node`, and the same Python entrypoint.

- [ ] **Step 2: Run focused tests and verify they fail.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_launch_scripts.py -q`
  Expected: failures because the Slurm wrapper and testable launcher interface do not exist.

- [ ] **Step 3: Implement portable torchrun wrapper and environment validation.**

  Resolve repository root, require an explicit config, set `OMP_NUM_THREADS` only when unset, choose a free/default master port, and fail with a readable message when requested `nproc` differs from configured expected world-size.

- [ ] **Step 4: Implement Slurm submission wrapper and template.**

  Keep resource flags overridable through CLI/environment; use `srun` to invoke the same `launch_torchrun.sh`; write logs/checkpoints under configured output root; never duplicate training logic in shell.

- [ ] **Step 5: Run launcher tests and 2-process CPU smoke where supported.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_launch_scripts.py tests/test_torchrun_smoke.py -q`
  Expected: launcher tests pass; torchrun smoke is skipped only when the host lacks the required backend and reports the reason.
  Commit: `git add scripts tests/test_launch_scripts.py tests/test_torchrun_smoke.py && git commit -m "feat: add torchrun and slurm launchers"`

### Task 7: Make the package and delivery artifacts reproducible

**Files:**
- Modify: `pyproject.toml`
- Create: `requirements.lock`
- Create: `configs/sample_parquet.yaml`
- Create: `data/sample/manifest.json`
- Create: `docs/DATASET_GUIDE.md`
- Modify: `docs/CLI_COMMANDS.md`
- Modify: `README.md`
- Create: `.github/workflows/ci.yml`
- Test: `tests/test_fresh_install.py`

**Interfaces:**
- `m3-prepare --source-format parquet --dataset-root PATH --output-root PATH`
- `m3-run --config configs/full_repro.yaml --stage preflight train evaluate audit report`

- [ ] **Step 1: Write failing fresh-install and sample-config tests.**

  Build a wheel in an isolated temporary environment, assert that `m3_platform` and all `m3-* --help` commands import without repository-relative source paths, and assert that the sample Parquet config points only to external data/checkpoint locations.

- [ ] **Step 2: Run focused tests and verify they fail before packaging changes.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_fresh_install.py -q`
  Expected: failure for the missing lock/sample/CI contract.

- [ ] **Step 3: Add dependency pinning and optional Parquet dependency.**

  Add `pyarrow` with a documented minimum version; generate `requirements.lock` for Python 3.11/CUDA server variants without pinning GPU-specific wheels to a Windows-only build. Document the supported PyTorch/CUDA matrix.

- [ ] **Step 4: Update delivery documentation and CI.**

  Document external data preparation, both hash meanings, explicit time split, event modes, world-size resume rule, ASCII-path editable-install workaround, torchrun and Slurm commands. CI must install from wheel, run CLI help, run sample prepare/validate, and execute CPU tiny tests.

- [ ] **Step 5: Run packaging tests and commit.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_fresh_install.py tests/test_cli.py tests/test_config_full_repro.py -q`
  Expected: all pass.
  Commit: `git add pyproject.toml requirements.lock configs/sample_parquet.yaml data/sample/manifest.json docs/DATASET_GUIDE.md docs/CLI_COMMANDS.md README.md .github/workflows/ci.yml tests/test_fresh_install.py && git commit -m "build: add reproducible delivery artifacts"`

### Task 8: Full regression, local smoke, and server acceptance checklist

**Files:**
- Modify: `docs/superpowers/specs/2026-09-02-full-data-distributed-reproduction-design.md` only if an implemented interface differs from the approved design.
- Create: `docs/OPERATIONS_RUNBOOK.md`
- Create: `qa/full_repro_acceptance.py`

- [ ] **Step 1: Run the complete local regression suite.**

  Run: `.\.venv\Scripts\python.exe -m pytest tests model/tests -q`
  Expected: all existing and new tests pass with zero failures.

- [ ] **Step 2: Run a fresh local small-repro pipeline.**

  Use a temporary output root and the fixture/small config; verify prepare, train/released baseline, audit, and report each produce expected artifacts and provenance. Confirm original raw data and released checkpoints are not modified.

- [ ] **Step 3: Run server-side 2-GPU smoke and interruption/resume acceptance.**

  Execute `scripts/launch_torchrun.sh --config configs/full_repro.yaml --nproc 2 -- ...` on the target CUDA image; interrupt after a checkpoint, resume with the same world-size, and compare step count, manifest hashes, and deterministic summary against an uninterrupted fixture run.

- [ ] **Step 4: Run the complete-data validation gate.**

  Import the customer-provided Wind data to Parquet, verify both hashes are recorded, run audit before training, confirm `event_mode` is correct, and require an explicit sign-off for any `proxy_events` result.

- [ ] **Step 5: Write the operations runbook and final verification record.**

  Record installation, data import, launch commands, checkpoint locations, resume procedure, failure recovery, expected artifact tree, and known limits. Run: `git status --short` and archive the exact test/acceptance outputs with the release metadata.

