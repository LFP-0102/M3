from pathlib import Path

from m3_platform.data_pipeline.convert.service import prepare_dataset


def test_prepare_dataset_dispatches_wind_csv(tmp_path: Path, monkeypatch):
    called = {}
    def fake(argv):
        called["argv"] = argv
        output = Path(argv[argv.index("--output") + 1])
        output.mkdir(parents=True)
        (output / "manifest.json").write_text('{"legacy_npz": true, "event_mode": "proxy_events"}', encoding="utf-8")
    monkeypatch.setattr("m3_platform.data_pipeline.convert.wind_csv.main", fake)
    result = prepare_dataset("wind_csv", tmp_path / "raw", tmp_path / "out", days=["20240102"], codes=["000001.SZ"])
    assert "--source-root" in called["argv"]
    assert result.event_mode == "proxy_events"


def test_prepare_dataset_dispatches_constituents_without_empty_codes(tmp_path: Path, monkeypatch):
    called = {}
    def fake(argv):
        called["argv"] = argv
        output = Path(argv[argv.index("--output") + 1]); output.mkdir(parents=True)
        (output / "manifest.json").write_text('{"legacy_npz": true, "event_mode": "proxy_events"}', encoding="utf-8")
    monkeypatch.setattr("m3_platform.data_pipeline.convert.wind_csv.main", fake)
    prepare_dataset("wind_csv", tmp_path / "raw", tmp_path / "out", days=["20240102"], constituents=tmp_path / "stocks.csv")
    assert "--constituents" in called["argv"]
    assert "--codes" not in called["argv"]
