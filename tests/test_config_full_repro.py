import os

import pytest
from pydantic import ValidationError

from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.data_config import expand_env_path


def test_full_config_requires_explicit_split_strategy():
    with pytest.raises(ValidationError):
        M3Config(
            data={"dataset_root": "/data/m3", "manifest": "/data/m3/manifest.json", "event_mode": "strict_events"},
            splits={"train": ["20240101"], "val": ["20240102"], "test": ["20240103"]},
        )


def test_random_strategy_is_accepted_only_when_explicit():
    cfg = M3Config(
        data={"dataset_root": "/data/m3", "manifest": "/data/m3/manifest.json", "event_mode": "strict_events"},
        splits={"strategy": "random", "train": ["train"], "val": ["val"], "test": ["test"]},
    )
    assert cfg.splits.strategy == "random"


def test_small_repro_gets_legacy_time_default():
    cfg = M3Config(splits={"train": ["20240101"]})
    assert cfg.splits.strategy == "time"


def test_expand_env_path(monkeypatch, tmp_path):
    monkeypatch.setenv("M3_DATA_ROOT", str(tmp_path))
    assert expand_env_path("${M3_DATA_ROOT}/events") == tmp_path / "events"

