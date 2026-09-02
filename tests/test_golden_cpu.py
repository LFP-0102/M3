"""Golden equivalence: orchestrator train(released)/audit vs the frozen baseline.

The frozen raw CSVs were removed from data/raw, so prepare can't be regenerated
here (prepare equivalence was proven in Phase 3).  This test seeds
``_smoke_out/shards`` from ``golden/small_repro/shards`` and validates the
orchestrator's train(released) + audit wiring against the golden artifacts,
normalizing the output-root prefix.

The golden embeds the relative output root ``repro\\outputs\\small_repro`` (the
legacy driver ran with a relative --output-root), so this test also passes a
relative output_root and normalizes to that string.

evaluate (GPU rollout) and in-memory/streaming training are validated on the
GPU server (see golden/README.md).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from m3_platform.data_pipeline.orchestrator import M3Pipeline
from m3_platform.runtime_config.pipeline_config import M3Config

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO / "golden" / "small_repro"
REL_BASELINE = Path("repro/outputs/small_repro")  # frozen path form embedded in golden artifacts
SMOKE = Path("_smoke_out")  # relative, mirrors the legacy invocation


def _normalize_value(value: Any) -> Any:
    """Replace the smoke output-root token inside decoded JSON string values."""
    if isinstance(value, str):
        return value.replace("_smoke_out", str(REL_BASELINE))
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_value(item) for key, item in value.items()}
    return value


def _cmp_json(rel: str) -> tuple[bool, str]:
    golden_path = GOLDEN_DIR / rel
    smoke_path = SMOKE / rel
    if not golden_path.exists() or not smoke_path.exists():
        return False, f"{rel}: missing ({golden_path.exists()=} {smoke_path.exists()=})"
    a = json.loads(golden_path.read_text(encoding="utf-8"))
    b = _normalize_value(json.loads(smoke_path.read_text(encoding="utf-8")))
    if a == b:
        return True, f"{rel}: identical (after output-root normalization)"
    return False, f"{rel}: differs (normalized)"


def _cmp_text(rel: str) -> tuple[bool, str]:
    golden_path = GOLDEN_DIR / rel
    smoke_path = SMOKE / rel
    if not golden_path.exists() or not smoke_path.exists():
        return False, f"{rel}: missing ({golden_path.exists()=} {smoke_path.exists()=})"
    a = golden_path.read_text(encoding="utf-8")
    b = smoke_path.read_text(encoding="utf-8").replace("_smoke_out", str(REL_BASELINE))
    if a == b:
        return True, f"{rel}: identical (after output-root normalization)"
    return False, f"{rel}: differs (normalized)"


def _cmp_npz(rel: str) -> tuple[bool, str]:
    a = np.load(GOLDEN_DIR / rel)
    b = np.load(SMOKE / rel)
    if set(a.files) != set(b.files):
        return False, f"{rel}: key sets differ {sorted(a.files)} vs {sorted(b.files)}"
    for key in a.files:
        if not np.array_equal(a[key], b[key]):
            return False, f"{rel}[{key}]: arrays differ"
    return True, f"{rel}: arrays byte-equal"


def _make_smoke_manifest_self_consistent() -> None:
    """Point the copied smoke manifest at the smoke shards (the golden embeds the
    frozen output root, which will no longer exist once repro/ is retired).

    Rewriting on the *decoded* JSON is required: the embedded paths are JSON
    string escapes (``\\``), so text-level replacement can never match.
    """
    manifest_path = SMOKE / "shards" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["legacy_npz"] = True
    baseline = str(REL_BASELINE)
    posix = REL_BASELINE.as_posix()
    for record in manifest.get("shards", []):
        output = record.get("output")
        if output:
            record["output"] = output.replace(baseline, str(SMOKE)).replace(posix, SMOKE.as_posix())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def test_golden() -> None:
    os.chdir(REPO)
    if SMOKE.exists():
        shutil.rmtree(SMOKE)

    shutil.copytree(GOLDEN_DIR / "shards", SMOKE / "shards")
    _make_smoke_manifest_self_consistent()

    config = M3Config.model_validate(json.loads((REPO / "configs" / "small_repro.json").read_text(encoding="utf-8")))
    pipe = M3Pipeline(config, output_root=SMOKE)

    pipe.run_train()
    pipe.run_audit()

    results = [
        _cmp_json("train/metadata.json"),
        _cmp_json("train/history.json"),
        _cmp_json("audit/audit.json"),
        _cmp_text("audit/audit.md"),
        _cmp_npz("train/feature_clip.npz"),
    ]

    # ar_best.pt / ar_latest.pt are copies of model/base/best.pt.
    src = (REPO / "model" / "base" / "best.pt").read_bytes()
    results.append((src == (SMOKE / "train" / "ar_best.pt").read_bytes(), "train/ar_best.pt == model/base/best.pt"))
    results.append((src == (SMOKE / "train" / "ar_latest.pt").read_bytes(), "train/ar_latest.pt == model/base/best.pt"))

    failed = [msg for ok, msg in results if not ok]
    for ok, msg in results:
        print(("PASS " if ok else "FAIL ") + msg)
    assert not failed, "\n".join(failed)
    print(f"\nAll {len(results)} golden checks passed.")


if __name__ == "__main__":
    test_golden()
