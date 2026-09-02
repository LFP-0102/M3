import tempfile
import unittest
import inspect

import numpy as np
import torch

from vq_order_model.training.tokenizer_train import train_tokenizer
from vq_order_model.vq_tokenizer2.config import Tokenizer2Config, get_tokenizer2_config
from vq_order_model.vq_tokenizer2.model import TickAwareVQOrderTokenizer


class TokenizerTrainingTest(unittest.TestCase):
    def test_paper_defaults_are_used(self):
        config = get_tokenizer2_config("base", seq_len=1024, max_seq_len=1024)
        self.assertEqual((config.d_model, config.ff_dim, config.n_heads, config.codebook_size), (384, 1536, 6, 32768))
        self.assertEqual(inspect.signature(train_tokenizer).parameters["open_tick_weight"].default, 0.001)

    def test_one_step_writes_compatible_checkpoint(self):
        config = Tokenizer2Config(seq_len=4, max_seq_len=4, d_model=16, ff_dim=32, n_layers=1, n_heads=4,
                                  feature_embed_dim=8, latent_dim=8, codebook_size=8, vq_kmeans_init=False)
        model = TickAwareVQOrderTokenizer(config)
        events = torch.zeros(2, 4, 5)
        events[..., 3:] = torch.tensor([0.0, 1.0])
        state = torch.ones(2, 6)
        with tempfile.TemporaryDirectory() as tmp:
            result = train_tokenizer(model, [(events, state)], epochs=1, max_steps=1, checkpoint_path=f"{tmp}/best.pt")
            self.assertEqual(result["steps"], 1)
            payload = torch.load(f"{tmp}/best.pt", map_location="cpu")
            self.assertIn("model_state_dict", payload)
            self.assertEqual(payload["model_config"]["codebook_size"], 8)


if __name__ == "__main__":
    unittest.main()
