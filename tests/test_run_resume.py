"""Pipeline CLI audit stage (migrated from qa/test_run_all_resume.py).

Runs the audit stage of ``m3_platform.cli.run`` against a hand-built shard
fixture and checks the JSON + markdown artifacts are written.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class RunAuditStageTest(unittest.TestCase):
    def test_audit_stage_writes_json_and_markdown_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            shard = temp_path / "shards" / "20240102" / "000001.SZ" / "events.npz"
            shard.parent.mkdir(parents=True)
            events = np.array([[0.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.1, 0.0, 0.0]], dtype=np.float32)
            lob = np.zeros((2, 2, 10, 2), dtype=np.float32)
            lob[:, 0, 0, 0] = 10.1
            lob[:, 1, 0, 0] = 10.0
            state = np.ones((2, 6), dtype=np.float32)
            np.savez(shard, events=events, lob=lob, initial_state=state, times=np.array([93000000, 930000100]))
            (shard.parent.parent.parent / "manifest.json").write_text(json.dumps({"legacy_npz": True, "event_mode": "proxy_events", "shards": [{"output": str(shard), "status": "ok"}]}), encoding="utf-8")
            config = temp_path / "config.json"
            config.write_text(json.dumps({"output_root": str(temp_path), "prepare": {}, "splits": {}, "train": {}, "evaluate": {}}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "m3_platform.cli.run", "--config", str(config), "--stage", "audit"],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((temp_path / "audit" / "audit.json").exists())
            self.assertTrue((temp_path / "audit" / "audit.md").exists())


if __name__ == "__main__":
    unittest.main()
