"""Prepare source validation (migrated from qa/test_prepare_source_validation.py)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from m3_platform.data_pipeline.convert.wind_csv import main as prepare_main


class PrepareValidationTest(unittest.TestCase):
    def test_existing_output_is_not_skipped_when_source_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            destination = out / "20240102" / "000001.SZ" / "events.npz"
            destination.parent.mkdir(parents=True)
            np.savez(destination, events=np.zeros((2, 5), dtype=np.float32))
            prepare_main(["--source-root", str(root / "raw"), "--days", "20240102",
                          "--codes", "000001.SZ", "--output", str(out)])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["shards"][0]["status"], "missing_source")
            self.assertTrue(manifest["legacy_npz"])


if __name__ == "__main__":
    unittest.main()
