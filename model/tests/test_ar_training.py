import math
import tempfile
import unittest

import torch

from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive


def _tiny_config(**overrides):
    return get_order_ar_config("tiny", codebook_size=8, use_lob_prefix=True, lob_prefix_tokens=2,
                               max_position_embeddings=16, lob_encoder_heads=4, **overrides)


def _batch(n=2, seq=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(0, 8, (n, seq), generator=generator),
        "lob": torch.ones(n, 2, 10, 2),
        "initial_state": torch.ones(n, 6),
    }


class ARTrainingTest(unittest.TestCase):
    def test_one_step_writes_checkpoint(self):
        config = _tiny_config()
        batches = [_batch(n=2)]
        with tempfile.TemporaryDirectory() as tmp:
            result = train_autoregressive(config, batches, epochs=1, max_steps=1, checkpoint_path=f"{tmp}/best.pt")
            self.assertEqual(result["steps"], 1)
            payload = torch.load(f"{tmp}/best.pt", map_location="cpu")
            self.assertIn("ar_config", payload)
            self.assertIn("model_state_dict", payload)
            self.assertIn("config_hash", payload["metadata"])
            self.assertIn("config_snapshot", payload["metadata"])

    def test_lob_training_requires_real_initial_state(self):
        config = _tiny_config()
        batches = [{"input_ids": torch.randint(0, 8, (1, 4)), "lob": torch.ones(1, 2, 10, 2)}]
        with self.assertRaises(ValueError):
            train_autoregressive(config, batches, epochs=1, max_steps=1)


class ARTrainingAdvancedTest(unittest.TestCase):
    def test_grad_accum_equivalence(self):
        # 2 micro-batches x 2 samples with accum=2 must match 1 batch x 4 samples
        # with accum=1: same data, same initial weights -> same optimizer step.
        config = _tiny_config()
        sample = _batch(n=4, seed=0)
        first_half = {k: v[:2] for k, v in sample.items()}
        second_half = {k: v[2:] for k, v in sample.items()}
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(0)
            r_accum = train_autoregressive(config, [first_half, second_half], epochs=1, max_steps=1,
                                           grad_accum_steps=2, checkpoint_path=f"{tmp}/accum.pt")
            torch.manual_seed(0)
            r_plain = train_autoregressive(config, [sample], epochs=1, max_steps=1,
                                           checkpoint_path=f"{tmp}/plain.pt")
        self.assertEqual(r_accum["steps"], 1)
        self.assertEqual(r_plain["steps"], 1)
        w_accum = r_accum["model"].state_dict()
        w_plain = r_plain["model"].state_dict()
        max_diff = max(float((w_accum[k] - w_plain[k]).abs().max()) for k in w_accum)
        self.assertLess(max_diff, 1e-4)

    def test_save_every_force_saves_final_step(self):
        config = _tiny_config()
        batches = [_batch(seed=i) for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            result = train_autoregressive(config, batches, epochs=1, max_steps=5, save_every=2,
                                          checkpoint_path=f"{tmp}/latest.pt")
            self.assertEqual(result["steps"], 5)
            payload = torch.load(f"{tmp}/latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(payload["global_step"], 5)

    def test_bf16_smoke(self):
        config = _tiny_config()
        batches = [_batch(seed=i) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            result = train_autoregressive(config, batches, epochs=1, max_steps=2,
                                          mixed_precision="bf16", checkpoint_path=f"{tmp}/latest.pt")
            self.assertEqual(result["steps"], 2)
            self.assertTrue(all(math.isfinite(float(h["loss"])) for h in result["history"]))

    def test_gradient_checkpointing_enables_backbone(self):
        config = _tiny_config()
        batches = [_batch(seed=i) for i in range(3)]
        result = train_autoregressive(config, batches, epochs=1, max_steps=1, gradient_checkpointing=True)
        self.assertEqual(result["steps"], 1)
        # _enable_gradient_checkpointing turns off cache alongside the recompute
        # mode; the config flag is the reliable marker across transformers versions.
        self.assertIs(result["model"].llama.config.use_cache, False)

    def test_cosine_schedule_lr_decays(self):
        config = _tiny_config()
        batches = [_batch(seed=i) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            result = train_autoregressive(config, batches, epochs=1, max_steps=10, lr=1e-3,
                                          warmup_steps=2, lr_schedule="cosine",
                                          checkpoint_path=f"{tmp}/latest.pt")
            self.assertEqual(result["steps"], 10)
            payload = torch.load(f"{tmp}/latest.pt", map_location="cpu", weights_only=False)
            last_lr = float(payload["scheduler_state_dict"]["_last_lr"][0])
            # warmup peaked at lr at step 2, then cosine decayed to ~0 at step 10
            self.assertLess(last_lr, 0.5 * 1e-3)


if __name__ == "__main__":
    unittest.main()
