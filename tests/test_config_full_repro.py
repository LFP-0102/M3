import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.data_config import expand_env_path
from m3_platform.cli._base import load_config, make_pipeline


def test_full_repro_expands_all_pipeline_paths(monkeypatch, tmp_path):
    data_root = tmp_path / "data"
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("M3_DATA_ROOT", str(data_root))
    monkeypatch.setenv("M3_OUTPUT_ROOT", str(output_root))
    config_path = Path(__file__).resolve().parents[1] / "configs" / "full_repro.yaml"
    config = load_config(config_path)
    pipe = make_pipeline(config, None)
    assert config.data.dataset_root == str(data_root)
    assert Path(config.data.manifest) == data_root / "manifest.json"
    assert config.prepare.dataset_root == str(data_root)
    assert Path(config.output_root) == output_root / "m3-run"
    assert pipe.output_root == output_root / "m3-run"


def test_unset_path_variable_is_a_clear_config_error(monkeypatch):
    monkeypatch.delenv("M3_DATA_ROOT", raising=False)
    monkeypatch.delenv("M3_OUTPUT_ROOT", raising=False)
    config_path = Path(__file__).resolve().parents[1] / "configs" / "full_repro.yaml"
    with pytest.raises(ValidationError, match="environment variable is not set"):
        load_config(config_path)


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
