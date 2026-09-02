from pathlib import Path

import pytest


def test_dataset_name_resolves_under_data_root(tmp_path: Path):
    from m3_platform.common.dataset_selection import resolve_dataset_root

    (tmp_path / "demo").mkdir()
    root = resolve_dataset_root("demo", data_root=tmp_path)
    assert root == tmp_path / "demo"


def test_dataset_name_rejects_path_traversal(tmp_path: Path):
    from m3_platform.common.dataset_selection import resolve_dataset_root

    with pytest.raises(ValueError, match="dataset name"):
        resolve_dataset_root("../outside", data_root=tmp_path)


def test_discover_single_date_dataset_and_codes(tmp_path: Path):
    from m3_platform.common.dataset_selection import discover_days_and_codes

    dataset = tmp_path / "20260105"
    (dataset / "000001.SZ").mkdir(parents=True)
    (dataset / "000002.SZ").mkdir(parents=True)
    assert discover_days_and_codes(dataset, dataset_name="20260105") == (
        ["20260105"],
        ["000001.SZ", "000002.SZ"],
    )


def test_wind_converter_accepts_dataset_direct_code_layout(tmp_path: Path):
    from m3_platform.data_pipeline.convert.wind_csv import resolve_source_folder

    dataset = tmp_path / "20260105"
    direct = dataset / "000001.SZ"
    direct.mkdir(parents=True)
    assert resolve_source_folder(dataset, "20260105", "000001.SZ") == direct


def test_run_cli_exposes_dataset_name_and_data_root():
    from m3_platform.cli.run import _build_parser

    args = _build_parser().parse_args(["--dataset", "demo", "--format", "wind_csv"])
    assert args.dataset == "demo"
    assert args.source_format == "wind_csv"
