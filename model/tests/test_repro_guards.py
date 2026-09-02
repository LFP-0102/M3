import unittest

import numpy as np
import torch

from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive
from vq_order_model.training.data import EventWindowDataset
from vq_order_model.training.tokenizer_train import tokenizer_health_check, train_tokenizer
from vq_order_model.vq_tokenizer2.config import Tokenizer2Config
from vq_order_model.vq_tokenizer2.model import TickAwareVQOrderTokenizer
from m3_platform.model_eval.service import aggregate


class ReproGuardsTest(unittest.TestCase):
    def test_tokenizer_repeats_short_loader_to_reach_max_steps(self):
        config = Tokenizer2Config(seq_len=4, max_seq_len=4, d_model=16, ff_dim=32, n_layers=1,
                                  n_heads=4, feature_embed_dim=8, latent_dim=8, codebook_size=8,
                                  vq_kmeans_init=False)
        model = TickAwareVQOrderTokenizer(config)
        events = torch.zeros(1, 4, 5)
        events[..., 3:] = torch.tensor([0.0, 1.0])
        result = train_tokenizer(model, [(events, torch.ones(1, 6))], epochs=1, max_steps=3)
        self.assertEqual(result["steps"], 3)

    def test_ar_history_contains_validation_metrics(self):
        config = get_order_ar_config("tiny", codebook_size=8, use_lob_prefix=True, lob_prefix_tokens=2,
                                     max_position_embeddings=16, lob_encoder_heads=4)
        batch = {"input_ids": torch.randint(0, 8, (1, 4)), "lob": torch.ones(1, 2, 10, 2),
                 "initial_state": torch.ones(1, 6)}
        result = train_autoregressive(config, [batch], epochs=1, max_steps=1,
                                      validation_dataloader=[batch])
        self.assertIn("val_loss", result["history"][0])

    def test_tokenizer_dataset_returns_window_start_state(self):
        events = np.zeros((8, 5), dtype=np.float32)
        states = np.arange(8 * 6, dtype=np.float32).reshape(8, 6)
        dataset = EventWindowDataset(events, 4, stride=2, initial_state=states)
        item = dataset[1]
        self.assertIsInstance(item, dict)
        torch.testing.assert_close(item["initial_state"], torch.as_tensor(states[2]))

    def test_collapsed_tokenizer_fails_health_check(self):
        with self.assertRaises(ValueError):
            tokenizer_health_check({"code_perplexity": 5.7, "microbatch_code_usage": 107}, codebook_size=32768)

    def test_aggregate_excludes_degenerate_windows(self):
        reports = [
            {"degenerate": True, "trajectory": {"1": {"ks": 0.0, "wasserstein": 0.0}},
             "real_stylized_facts": {"absolute_return_autocorrelation": 0.0, "kurtosis": 1.0},
             "generated_stylized_facts": {"absolute_return_autocorrelation": 0.0, "kurtosis": 1.0},
             "features": {"add_fraction": {"real": 1.0, "generated": 1.0},
                          "relative_open_price(adds)": {"ks": 0.0}, "log_volume(adds)": {"ks": 0.0},
                          "delta_time_seconds": {"ks": 0.0}}},
            {"degenerate": False, "trajectory": {"1": {"ks": 0.4, "wasserstein": 0.2}},
             "real_stylized_facts": {"absolute_return_autocorrelation": 0.1, "kurtosis": 2.0},
             "generated_stylized_facts": {"absolute_return_autocorrelation": 0.2, "kurtosis": 3.0},
             "features": {"add_fraction": {"real": 0.5, "generated": 0.6},
                          "relative_open_price(adds)": {"ks": 0.3}, "log_volume(adds)": {"ks": 0.2},
                          "delta_time_seconds": {"ks": 0.1}}},
        ]
        result = aggregate(reports)
        self.assertEqual(result["windows_total"], 2)
        self.assertEqual(result["windows_valid"], 1)
        self.assertAlmostEqual(result["ks_horizon1"], 0.4)


if __name__ == "__main__":
    unittest.main()
