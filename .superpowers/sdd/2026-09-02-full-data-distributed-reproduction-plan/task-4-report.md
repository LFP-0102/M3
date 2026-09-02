# Task 4 implementation report

## Status

Implemented and committed as `ed352253` (`feat: stream parquet data and enforce distributed resume`),
with follow-up commits `2b4cef7a` (Parquet evaluation input) and `f50587e6`
(sampler/AMP checkpoint aliases); report commit is `179ac395`.

## Delivered

- Added `build_dataset_reader(DataConfig)` and a streaming `ParquetEventDataset`.
  Canonical Parquet partitions are consumed one shard at a time, with deterministic
  rank/worker partitioning and manifest `event_mode` validation. Existing NPZ
  loading remains available for `small_repro`.
- Added distributed resume helpers: `validate_resume_state`,
  `capture_training_state`, and rank-zero `save_checkpoint_atomic`.
- Resume now rejects checkpoint/current `world_size` mismatches by default.
  `allow_world_size_change=True` emits a runtime warning and marks the checkpoint
  metadata as experimental.
- Checkpoints now include optimizer/scheduler/AMP slots, sampler/data cursor,
  Python/NumPy/Torch RNG state, rank/world-size, and manifest provenance keys
  when supplied.
- Training metadata propagation includes manifest hashes, schema version, and
  event mode for streaming runs. Tokenization accepts Parquet shard input.
- Distributed initialization selects NCCL for CUDA and Gloo for CPU smoke runs.

## Verification

- `tests/test_distributed_resume_policy.py`: **4 passed**.
- `model/tests/test_ar_resume.py model/tests/test_ar_training.py`: **10 passed**.
- `tests/test_tokenize_streaming.py`: **4 passed**.
- Combined focused run: **14 passed** (PyArrow reader integration skipped locally
  because PyArrow is not installed in this Windows environment).
- Python compilation completed successfully.

## Concerns / follow-ups

- Install the optional `pyarrow` dependency and run the Parquet integration test
  on the server/CI image.
- The existing AR trainer's DDP path requires a CUDA DDP target; CPU distributed
  initialization is available for launcher smoke but full CPU DDP training is not
  enabled.
- Evaluation still uses the legacy NPZ CLI path; Task 5/7 integration should
  route full-data evaluation through the same reader and provenance contract.
