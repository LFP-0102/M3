from pathlib import Path
import pytest

from m3_platform.data_pipeline.tokenize import _partition_tags

def test_partition_tags_parse_hive_components():
    assert _partition_tags(Path("events/day=20240101/code=000001.SZ/part-0.parquet")) == ("20240101", "000001.SZ")
