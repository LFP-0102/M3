import json
from pathlib import Path

from m3_platform.model_eval.report import write_report
from m3_platform.common.run_context import RunContext
from m3_platform.data_pipeline.contract import DatasetManifest
from m3_platform.runtime_config.pipeline_config import M3Config


def _fixture(tmp_path: Path, mode: str):
    (tmp_path / "shards").mkdir()
    (tmp_path / "train").mkdir()
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "shards" / "manifest.json").write_text(json.dumps({"source_root": "x", "sessions": "all", "gap_policy": "reset", "paper_encoding": {"format": "x"}, "event_mode": mode, "shards": []}), encoding="utf-8")
    (tmp_path / "train" / "metadata.json").write_text(json.dumps({"tokenizer_steps": 0, "model_size": "tiny", "window_size": 1, "stride": 1, "ar_steps": 0, "seed": 1}), encoding="utf-8")
    summary = {"windows": 0, "ks_horizon1": 0, "wasserstein_horizon1": 0, "real_abs_return_autocorr": 0, "generated_abs_return_autocorr": 0, "real_kurtosis": 0, "generated_kurtosis": 0, "add_fraction_real": 0, "add_fraction_generated": 0, "ks_rel_price_adds": 0, "ks_log_volume_adds": 0, "ks_delta_time": 0}
    (tmp_path / "evaluation" / "evaluation.json").write_text(json.dumps({"summary": summary, "plots": []}), encoding="utf-8")
    config = M3Config(output_root=str(tmp_path), splits={"strategy": "time", "train": [], "val": []})
    manifest = DatasetManifest(event_mode=mode, partitions=[])
    return config, RunContext.capture(config, manifest, tmp_path)


def test_proxy_report_is_not_labeled_strict_reproduction(tmp_path: Path):
    config, provenance = _fixture(tmp_path, "proxy_events")
    report = write_report(config.model_dump(), tmp_path, tmp_path / "evaluation", 0.0, provenance=provenance)
    text = report.read_text(encoding="utf-8")
    assert "event_mode" in text and "proxy_events" in text
    assert "strict reproduction" in text
    assert "strict reproduction（event_mode=proxy_events）" not in text

