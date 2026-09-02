# M3 Training Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a minimal, reusable training pipeline for the released M3 model components without changing inference interfaces.

**Architecture:** Introduce dataset utilities for normalized event/LOB arrays, a tokenizer training loop, and a LOB-conditioned autoregressive training loop. Each loop exposes a small Python API plus a CLI entry point, saves a checkpoint compatible with the existing loaders, and supports CPU smoke tests on synthetic data.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, unittest.

**Spec:** Approved in chat on 2026-08-31.

## Global Constraints

- Preserve existing inference APIs and checkpoint loading behavior.
- Training code must run on CPU for a tiny synthetic smoke test.
- Do not assume the unavailable CSI 300/500 raw dataset.
- Keep data format explicit: events `[N, 5]`, LOB `[N, 2, 10, 2]`.

### Task 1: Dataset utilities

**Files:**
- Create: `model/vq_order_model/training/__init__.py`
- Create: `model/vq_order_model/training/data.py`
- Test: `model/tests/test_training_data.py`

- [ ] Write tests for shape validation, window construction, and batch collation.
- [ ] Implement NumPy/Torch dataset helpers and explicit validation errors.
- [ ] Run unittest tests.

### Task 2: Tokenizer training loop

**Files:**
- Create: `model/vq_order_model/training/tokenizer_train.py`
- Create: `model/examples/train_tokenizer.py`
- Test: `model/tests/test_tokenizer_training.py`

- [ ] Write a failing CPU one-step training test.
- [ ] Implement optimizer, reconstruction loss, gradient clipping, validation, and checkpoint save.
- [ ] Add CLI loading `.npz`/`.npy` normalized events.
- [ ] Run focused and full tests.

### Task 3: LOB-conditioned autoregressive training loop

**Files:**
- Create: `model/vq_order_model/training/ar_train.py`
- Create: `model/examples/train_model.py`
- Test: `model/tests/test_ar_training.py`

- [ ] Write a failing test for token/LOB batch loss and checkpoint output.
- [ ] Implement causal next-token objective using the existing model class.
- [ ] Add optional tokenizer encoding and CPU-safe CLI.
- [ ] Run focused and full tests.

### Task 4: Documentation and smoke verification

**Files:**
- Modify: `model/README.md`
- Modify: `model/requirements.txt` only if needed.

- [ ] Document standardized data schema and commands.
- [ ] Run unittest suite and both CLIs on synthetic data.
- [ ] Verify existing minimal inference test remains green.
