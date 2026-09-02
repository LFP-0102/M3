import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.data_config import expand_env_path
from m3_platform.cli._base import load_config, make_pipeline
from m3_platform.data_pipeline.orchestrator import M3Pipeline


def test_full_repro_expands_all_pipeline_paths(monkeypatch, tmp_path):
    data_root = tmp_path / "data" / "raw"
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("M3_OUTPUT_ROOT", str(output_root))
    dataset = data_root / "my_dataset"
    (dataset / "20240101" / "000001.SZ").mkdir(parents=True)
    config_path = Path(__file__).resolve().parents[1] / "configs" / "full_repro.yaml"
    config = load_config(config_path)
    pipe = M3Pipeline(config, None, dataset_name="my_dataset", data_root=data_root)
    assert pipe.config.data.dataset_root == str(dataset)
    assert Path(pipe.config.data.manifest) == dataset / "manifest.json"
    assert pipe.config.prepare.dataset_root == str(dataset)
    assert pipe.config.prepare.days == ["20240101"]
    assert pipe.config.prepare.codes == ["000001.SZ"]
    assert Path(config.output_root) == output_root / "m3-run"
    assert pipe.output_root == output_root / "m3-run"


def test_dataset_path_is_not_required_in_config(monkeypatch):
    monkeypatch.setenv("M3_OUTPUT_ROOT", "D:/m3/outputs")
    monkeypatch.delenv("M3_DATA_ROOT", raising=False)
    config_path = Path(__file__).resolve().parents[1] / "configs" / "full_repro.yaml"
    config = load_config(config_path)
    assert config.data.dataset_root is None
    assert config.data.manifest is None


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
    monkeypatch.setenv("M3_OUTPUT_ROOT", str(tmp_path))
    assert expand_env_path("${M3_OUTPUT_ROOT}/events") == tmp_path / "events"


def test_named_dataset_accepts_explicit_days_when_name_is_not_a_date(tmp_path):
    dataset = tmp_path / "wind_2024"
    (dataset / "000001.SZ").mkdir(parents=True)
    config = M3Config(prepare={"max_events_per_shard": 10})
    pipe = M3Pipeline(config, tmp_path / "out", dataset_name="wind_2024", data_root=tmp_path,
                      days=["20240102"])
    assert pipe.config.prepare.days == ["20240102"]
