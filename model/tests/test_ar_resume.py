import tempfile
import unittest

import torch

from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive


class ARResumeTest(unittest.TestCase):
    def test_resume_restores_step_and_cursor(self):
        config = get_order_ar_config("tiny", codebook_size=8, use_lob_prefix=True, lob_prefix_tokens=2,
                                     max_position_embeddings=16, lob_encoder_heads=4)

        def batches():
            for i in range(2):
                yield {"input_ids": torch.randint(0, 8, (1, 4)), "lob": torch.ones(1, 2, 10, 2),
                       "initial_state": torch.ones(1, 6), "data_cursor": {"file_index": 0, "batch_index": i}}

        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/latest.pt"
            first = train_autoregressive(config, batches(), epochs=1, max_steps=1, checkpoint_path=path)
            second = train_autoregressive(config, batches(), epochs=1, max_steps=2, checkpoint_path=path,
                                          resume_path=path)
            self.assertEqual(first["steps"], 1)
            self.assertEqual(second["steps"], 2)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["global_step"], 2)
            self.assertIn("data_cursor", payload)


def _tiny_config():
    return get_order_ar_config("tiny", codebook_size=8, use_lob_prefix=True, lob_prefix_tokens=2,
                               max_position_embeddings=16, lob_encoder_heads=4)


def _batches(n=8):
    return [
        {"input_ids": torch.randint(0, 8, (1, 4)), "lob": torch.ones(1, 2, 10, 2),
         "initial_state": torch.ones(1, 6), "data_cursor": {"batch_index": i}}
        for i in range(n)
    ]


def _max_weight_diff(model_a, model_b) -> float:
    wa, wb = model_a.state_dict(), model_b.state_dict()
    return max(float((wa[k] - wb[k]).abs().max()) for k in wa)


class ARResumeAdvancedTest(unittest.TestCase):
    def test_resume_with_cosine_matches_fresh_run(self):
        # Resuming at step 4 and running to step 6 must equal a fresh 6-step run:
        # the scheduler lr and RNG state are both restored, so the steps are identical.
        # The cosine horizon must match across runs: the first run trains with the
        # same max_steps=6 (only 4 batches are fed, so it stops at step 4) and the
        # checkpoint persists scheduler_total_steps so the resume reuses it.
        config = _tiny_config()
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/latest.pt"
            torch.manual_seed(0)
            first = train_autoregressive(config, _batches()[:4], epochs=1, max_steps=6, lr=1e-3,
                                         warmup_steps=2, lr_schedule="cosine", checkpoint_path=path)
            self.assertEqual(first["steps"], 4)
            torch.manual_seed(0)
            resumed = train_autoregressive(config, _batches(), epochs=1, max_steps=6, lr=1e-3,
                                           warmup_steps=2, lr_schedule="cosine",
                                           checkpoint_path=path, resume_path=path)
            self.assertEqual(resumed["steps"], 6)
            torch.manual_seed(0)
            fresh = train_autoregressive(config, _batches(), epochs=1, max_steps=6, lr=1e-3,
                                         warmup_steps=2, lr_schedule="cosine",
                                         checkpoint_path=f"{tmp}/fresh.pt")
            self.assertEqual(fresh["steps"], 6)
            self.assertLess(_max_weight_diff(resumed["model"], fresh["model"]), 1e-5)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["scheduler_total_steps"], 6)

    def test_resume_with_grad_accum_continues_at_step_boundary(self):
        config = _tiny_config()
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/latest.pt"
            torch.manual_seed(0)
            first = train_autoregressive(config, _batches(), epochs=1, max_steps=2,
                                         grad_accum_steps=2, checkpoint_path=path)
            self.assertEqual(first["steps"], 2)
            torch.manual_seed(0)
            resumed = train_autoregressive(config, _batches(), epochs=1, max_steps=4,
                                           grad_accum_steps=2, checkpoint_path=path, resume_path=path)
            self.assertEqual(resumed["steps"], 4)
            torch.manual_seed(0)
            fresh = train_autoregressive(config, _batches(), epochs=1, max_steps=4,
                                         grad_accum_steps=2, checkpoint_path=f"{tmp}/fresh.pt")
            self.assertEqual(fresh["steps"], 4)
            self.assertLess(_max_weight_diff(resumed["model"], fresh["model"]), 1e-5)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["global_step"], 4)


if __name__ == "__main__":
    unittest.main()
