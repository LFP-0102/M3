from pathlib import Path

import pytest

from m3_platform.data_pipeline.convert.errors import PreparationError
from m3_platform.data_pipeline.orchestrator import M3Pipeline
from m3_platform.runtime_config.pipeline_config import M3Config


def test_run_prepare_raises_preparation_error_with_all_missing_partitions(tmp_path: Path):
    config = M3Config(
        output_root=str(tmp_path / "out"),
        prepare={
            "source_root": str(tmp_path / "missing"),
            "days": ["20240102", "20240103"],
            "codes": ["000001.SZ"],
        },
    )
    with pytest.raises(PreparationError) as exc:
        M3Pipeline(config, output_root=tmp_path / "out").run_prepare(force=False)
    message = str(exc.value)
    assert "20240102/000001.SZ" in message
    assert "20240103/000001.SZ" in message


def test_existing_output_is_preserved_when_prepare_refuses_overwrite(tmp_path: Path, monkeypatch):
    from m3_platform.data_pipeline.convert import wind_csv
    import numpy as np

    source = tmp_path / "raw" / "20240102" / "000001.SZ"
    source.mkdir(parents=True)
    for name in ("行情.csv", "逐笔委托.csv"):
        (source / name).write_text("placeholder", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    monkeypatch.setattr(wind_csv, "build_events", lambda *args, **kwargs: {
        "day": "20240102", "code": "000001.SZ", "status": "ok", "open_price": 1.0,
        "events": np.zeros((1, 5), dtype=np.float32),
        "lob": np.zeros((1, 2, 10, 2), dtype=np.float32),
        "initial_state": np.zeros((1, 6), dtype=np.float32),
        "times": np.zeros((1,), dtype=np.int64),
        "audit": {},
    })
    with pytest.raises(FileExistsError, match="output exists"):
        wind_csv.main([
            "--source-root", str(tmp_path / "raw"), "--days", "20240102", "--codes", "000001.SZ",
            "--output", str(output), "--strict-fail",
        ])
    assert sentinel.read_text(encoding="utf-8") == "keep"
