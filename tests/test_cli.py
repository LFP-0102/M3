"""CLI / config plumbing: strict pydantic validation, per-mode TrainConfig
defaults, config-value equivalence against the frozen small_repro.json, check
registry auto-discovery, and console-script help smoke tests.
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import pydantic

from m3_platform.cli._base import load_config
from m3_platform.data_validation.registry import list_checks
from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.train_config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]


class ConfigValidationTest(unittest.TestCase):
    def test_unknown_key_rejected_at_top_level(self):
        with self.assertRaises(pydantic.ValidationError):
            M3Config(**{"output_rot": "typo"})

    def test_unknown_key_rejected_in_train_section(self):
        with self.assertRaises(pydantic.ValidationError):
            M3Config(**{"train": {"model_siez": "tiny"}})

    def test_enum_enforced(self):
        with self.assertRaises(pydantic.ValidationError):
            TrainConfig(model_size="giant")
        with self.assertRaises(pydantic.ValidationError):
            TrainConfig(lr_schedule="step")
        with self.assertRaises(pydantic.ValidationError):
            TrainConfig(mixed_precision="fp16")

    def test_train_config_streaming_defaults(self):
        cfg = TrainConfig(tokenized_root="out/tokenized")
        self.assertEqual(cfg.batch_size, 96)
        self.assertEqual(cfg.lr, 2e-4)

    def test_train_config_inmemory_defaults(self):
        cfg = TrainConfig()
        self.assertEqual(cfg.batch_size, 8)
        self.assertEqual(cfg.lr, 3e-4)

    def test_train_config_explicit_values_win(self):
        cfg = TrainConfig(tokenized_root="out/tokenized", batch_size=32, lr=1e-3)
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.lr, 1e-3)


class ConfigEquivalenceTest(unittest.TestCase):
    def test_small_repro_values_roundtrip(self):
        """Every explicitly-specified key in the frozen small_repro.json must
        parse to the identical value via the platform config stack."""
        raw = json.loads((ROOT / "configs" / "small_repro.json").read_text(encoding="utf-8"))
        cfg = load_config(ROOT / "configs" / "small_repro.json")
        self.assertEqual(cfg.output_root, raw["output_root"])
        for section, model in (("prepare", cfg.prepare), ("train", cfg.train), ("evaluate", cfg.evaluate)):
            self.assertIsNotNone(model)
            dumped = model.model_dump()
            for key, value in raw[section].items():
                self.assertEqual(dumped[key], value, f"{section}.{key}")

    def test_default_config_path_exists(self):
        path = ROOT / "configs" / "small_repro.json"
        self.assertTrue(path.exists())


class RegistryTest(unittest.TestCase):
    def test_checks_autodiscovered(self):
        self.assertEqual(
            list_checks(),
            ["clip_exceedance", "constant_mid", "finiteness", "lob_shape",
             "manifest_schema", "timestamp_monotonic"],
        )


class CliSmokeTest(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                              capture_output=True, text=True)

    def test_run_help(self):
        proc = self._run("m3_platform.cli.run", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--stage", proc.stdout)
        self.assertIn("--dataset", proc.stdout)
        self.assertIn("--format", proc.stdout)

    def test_validate_help(self):
        proc = self._run("m3_platform.cli.validate", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_gen_config_help(self):
        proc = self._run("m3_platform.cli.gen_config", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_validate_list_checks(self):
        proc = self._run("m3_platform.cli.validate", "--list-checks")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for name in ("finiteness", "lob_shape", "constant_mid", "timestamp_monotonic",
                     "clip_exceedance", "manifest_schema"):
            self.assertIn(name, proc.stdout)


if __name__ == "__main__":
    unittest.main()
