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

