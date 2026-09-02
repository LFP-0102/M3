# Task 2 实施报告

## Status

已完成：新增 Parquet 输入准备适配器，扩展 `m3-prepare` 的 `--source-format`/`--dataset-root` 参数，并让 Wind CSV 缺失或无效必需分区以非零状态失败且不写成功 manifest。保留既有小规模 Wind CSV/NPZ 行为。

## Commit

- `3af884a4 feat: support parquet preparation and fail-fast inputs`

## Tests

- `\.venv\Scripts\python.exe -m pytest tests/test_prepare_parquet.py tests/test_prepare_missing_source.py -q`
  - 结果：`2 passed, 1 skipped`（Parquet 测试因当前环境缺少 `pyarrow` 自动跳过）。
- `\.venv\Scripts\python.exe -m pytest tests/test_prepare_validation.py tests/test_cli.py -q`
  - 结果：`14 passed`。

## 主要实现

- `ParquetConverter` 支持 canonical `events/day=.../code=.../*.parquet` 分区的筛选、复制、读取校验及 manifest 双 hash 写入。
- `PrepareConfig` 增加 `source_format`（`wind_csv`/`parquet`）和 `dataset_root`。
- `M3Pipeline.run_prepare` 按输入格式分发；Wind CSV 通过 `--strict-fail` 聚合缺失/无效分区并失败。
- Wind manifest 增加 schema/version、partition 列表、`manifest_hash` 与 `dataset_content_hash`（可生成分区时）。

## Concerns

1. 当前虚拟环境未安装 `pyarrow`，Parquet 集成测试只验证了收集与跳过逻辑；服务器/CI 需安装 Parquet 可选依赖后重跑。
2. Wind CSV 严格失败路径会删除本次输出目录以保证不留下“成功 manifest”；请勿把输出目录与其他制品混用。
3. `prepare_dataset(..., source_format="wind_csv")` 保留由 pipeline CLI 调用的旧适配入口，通用函数暂只直接实现 Parquet 分支。

## Review fixes

- Wind CSV manifests are explicitly marked `legacy_npz: true`; legacy audit/schema behavior remains intact.
- Strict Wind CSV preparation now uses a temporary sibling directory and atomic rename. Existing output is left untouched when validation fails or overwrite is not enabled.
- `prepare_dataset` now dispatches both `wind_csv` and `parquet` through their registered/authoritative converters.

Additional verification:

- `\.venv\Scripts\python.exe -m pytest tests/test_prepare_missing_source.py tests/test_prepare_validation.py tests/test_prepare_service.py -q` — `4 passed`.
- `\.venv\Scripts\python.exe -m pytest tests/test_prepare_parquet.py tests/test_prepare_missing_source.py tests/test_prepare_service.py tests/test_prepare_validation.py tests/test_cli.py -q` — `17 passed, 1 skipped` (`pyarrow` unavailable).

## PreparationError contract fix

- Added stable `m3_platform.data_pipeline.convert.errors.PreparationError`.
- `M3Pipeline.run_prepare` wraps Wind CSV and Parquet adapter failures in `PreparationError`; CLI continues returning nonzero through `cli_entry`.
- Aggregated missing-partition messages include every requested day/code pair.
- Regression suite: `tests/test_preparation_error.py` plus preparation tests — `5 passed`.

## Parquet atomicity and dispatch follow-up

- Parquet conversion now stages all copied/validated shards and manifest in a temporary sibling directory, replacing the destination only after complete success.
- Existing outputs remain untouched on validation errors or when overwrite is disabled; all destination/validation failures are exposed as `PreparationError`.
- Invalid Parquet partitions are aggregated into one error message.
- `prepare_dataset` accepts `constituents` and avoids emitting an empty `--codes` argument.
- Verification: preparation/error/dispatch tests — `6 passed`.

## Final Wind CSV failure-handling follow-up

- Per-partition conversion/parser exceptions are captured as `invalid_source`, allowing all requested partitions to be processed and reported before raising aggregated `PreparationError`.
- Strict overwrite uses a backup rename/swap; the previous valid output is restored if installation fails.
- Added malformed-partition aggregation and overwrite-preservation regressions.
- Verification: `tests/test_prepare_missing_source.py tests/test_prepare_validation.py tests/test_prepare_service.py tests/test_preparation_error.py` — `9 passed`.
