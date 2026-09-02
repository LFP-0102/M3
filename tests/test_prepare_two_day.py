"""Tests for the legacy prepare_two_day_dataset script (untouched legacy;
moved to tools/, kept alongside the migrated tests)."""

import csv
from pathlib import Path


def test_normalize_baostock_code():
    from tools.prepare_two_day_dataset import normalize_code

    assert normalize_code("sh.600000") == "600000.SH"
    assert normalize_code("sz.000001") == "000001.SZ"


def test_build_lob_from_quote_row_uses_ten_levels():
    from tools.prepare_two_day_dataset import build_lob_from_quote_row

    row = [0] * 67
    row[15] = 10000
    for i in range(10):
        row[17 + i] = 10010 + i
        row[27 + i] = 100 * (i + 1)
        row[37 + i] = 9990 - i
        row[47 + i] = 200 * (i + 1)
    lob = build_lob_from_quote_row(row)
    assert lob.shape == (2, 10, 2)
    assert lob[0, 0].tolist() == [10010, 100]
    assert lob[1, 0].tolist() == [9990, 200]


def test_write_manifest_does_not_touch_source(tmp_path):
    from tools.prepare_two_day_dataset import write_manifest

    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("original", encoding="utf-8")
    out = tmp_path / "processed"
    write_manifest(out, {"days": ["20240102", "20240103"]})
    assert (source / "keep.txt").read_text(encoding="utf-8") == "original"
    assert (out / "manifest.json").exists()
