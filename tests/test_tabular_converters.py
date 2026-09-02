import json
from pathlib import Path

import pytest

from m3_platform.data_pipeline.convert.registry import converter_names, get_converter
from m3_platform.data_pipeline.convert.tabular import TabularConverter, load_tabular_records, map_records
from m3_platform.data_pipeline.convert.errors import PreparationError
from m3_platform.runtime_config.prepare_config import PrepareConfig


def test_tabular_formats_are_registered():
    names = converter_names()
    assert {"csv", "excel", "jsonl"}.issubset(names)
    assert get_converter("csv").name == "csv"


def test_csv_mapping_accepts_named_columns_and_builds_standard_fields(tmp_path: Path):
    path = tmp_path / "events.csv"
    path.write_text("day,code,time,price,volume,action,side\n20240102,000001.SZ,1,10,5,1,1\n", encoding="utf-8")
    rows = load_tabular_records(path)
    mapped = map_records(rows, {"day": "day", "code": "code", "times": "time", "relative_open_price": "price", "log_volume": "volume", "action": "action", "side": "side"})
    assert mapped[0]["day"] == "20240102"
    assert mapped[0]["code"] == "000001.SZ"
    assert mapped[0]["action"] == 1


def test_jsonl_missing_source_fails_cleanly(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_tabular_records(tmp_path / "missing.jsonl")


def test_tabular_converter_missing_source_uses_preparation_error(tmp_path: Path):
    with pytest.raises(PreparationError):
        TabularConverter().convert(tmp_path / "missing", tmp_path / "out", mapping={})


def test_csv_fixture_converts_to_canonical_parquet(tmp_path: Path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "events.csv"
    header = ["day", "code", "time", "price", "volume", "dt", "action", "side"] + [f"lob_{i}" for i in range(40)] + ["mid", "bid", "ask", "session", "open", "ret"]
    values = ["20240102", "000001.SZ", "1", "0.1", "1", "0", "1", "1"] + ["0"] * 40 + ["1", "1", "1", "0", "1", "0"]
    path.write_text(",".join(header) + "\n" + ",".join(values) + "\n", encoding="utf-8")
    mapping = {"day": "day", "code": "code", "times": "time", "relative_open_price": "price", "log_volume": "volume", "delta_time_seconds": "dt", "action": "action", "side": "side", "lob": [f"lob_{i}" for i in range(40)], "initial_state": ["mid", "bid", "ask", "session", "open", "ret"]}
    manifest = TabularConverter().convert(tmp_path, tmp_path / "out", mapping=mapping)
    assert manifest.partitions and (tmp_path / "out" / manifest.partitions[0].path).exists()


def test_prepare_config_accepts_generic_tabular_format():
    cfg = PrepareConfig(source_format="jsonl", mapping={"day": "trade_date"})
    assert cfg.source_format == "jsonl"
