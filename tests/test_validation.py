"""Data-validation audit checks (migrated from qa/test_repro_audit.py)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from m3_platform.data_validation.snapshot import audit_shard
from m3_platform.data_validation.checks.manifest_schema import manifest_schema
from m3_platform.data_validation.registry import CheckContext


class ValidationTest(unittest.TestCase):
    def test_legacy_manifest_requires_explicit_marker(self):
        self.assertFalse(manifest_schema(CheckContext(manifest={"shards": []})).passed)
        self.assertTrue(manifest_schema(CheckContext(manifest={"legacy_npz": True, "shards": []})).passed)

    def test_audit_reports_finite_counts_and_degradation_without_mutating(self):
        events = np.array(
            [[0.01, 2.0, 0.0, 1.0, 1.0], [0.01, 2.0, 0.5, 1.0, 0.0], [0.01, 2.0, 1.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        lob = np.zeros((3, 2, 10, 2), dtype=np.float32)
        lob[:, 0, 0, 0] = 10.1
        lob[:, 1, 0, 0] = 10.0
        state = np.tile(np.array([10.05, 10.0, 10.1, 0.0, 10.05, 0.0], dtype=np.float32), (3, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.npz"
            np.savez(path, events=events, lob=lob, initial_state=state, times=np.array([93000000, 93000500, 93001000]))
            before = events.copy()
            report = audit_shard(path)
            self.assertEqual(report["events"], 3)
            self.assertTrue(report["finite"]["events"])
            self.assertEqual(report["event_mode"], "proxy_events")
            self.assertTrue(report["flags"]["constant_mid"])
            self.assertEqual(report["time"]["max"], 1.0)
            self.assertEqual(report["timestamps"]["gap_max_seconds"], 0.5)
            self.assertTrue(np.array_equal(events, before))
            json.dumps(report)


if __name__ == "__main__":
    unittest.main()
