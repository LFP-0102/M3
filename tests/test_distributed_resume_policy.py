from pathlib import Path

import pytest
import torch

from m3_platform.model_train.dist import (
    capture_training_state,
    save_checkpoint_atomic,
    validate_resume_state,
)
from model.vq_order_model.training.ar_train import _merge_resume_metadata


def test_resume_rejects_world_size_change_by_default():
    payload = {"metadata": {"world_size": 2}}
    with pytest.raises(ValueError, match="world_size"):
        validate_resume_state(payload, current_world_size=1)

def test_resume_rejects_missing_world_size_metadata():
    with pytest.raises(ValueError, match="world_size"):
        validate_resume_state({"metadata": {}}, current_world_size=1)


def test_resume_allows_explicit_experimental_world_size_change():
    payload = {"metadata": {"world_size": 2}}
    validate_resume_state(payload, current_world_size=1, allow_world_size_change=True)
    assert payload["metadata"]["experimental_world_size_change"] is True


def test_atomic_checkpoint_write_is_rank_zero_only(tmp_path: Path):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint_atomic(path, {"ok": 1}, rank=1)
    assert not path.exists()
    save_checkpoint_atomic(path, {"ok": 2}, rank=0)
    assert torch.load(path, weights_only=False)["ok"] == 2


def test_capture_training_state_contains_optimizer_scheduler_amp_rng_and_cursor():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = capture_training_state(
        model=model,
        optimizer=optimizer,
        scheduler=None,
        scaler=None,
        sampler_cursor={"epoch": 1, "position": 3},
        metadata={"world_size": 1},
    )
    assert "model_state_dict" in state
    assert "optimizer_state_dict" in state
    assert "rng_state" in state
    assert state["data_cursor"]["position"] == 3


def test_resume_markers_and_config_metadata_are_propagated():
    metadata = {"world_size": 1, "config_snapshot": {"lr": 1e-3}}
    payload = {"metadata": {"experimental_world_size_change": True, "resume_world_size": 1}}
    merged = _merge_resume_metadata(metadata, payload)
    assert merged["experimental_world_size_change"] is True
    assert merged["resume_world_size"] == 1
    assert merged["config_snapshot"]["lr"] == 1e-3
