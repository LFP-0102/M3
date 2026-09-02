"""Offline tokenization + streaming loader equivalence (migrated from
qa/test_tokenize_streaming.py).  Verifies the tokenized windows produced by
``m3_platform.data_pipeline.tokenize`` are covered exactly once by the
streaming loader with content identical to the in-memory reference, and that
DDP partitioning / shuffle determinism hold.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from m3_platform.data_pipeline.tokenize import main as tokenize_main
from m3_platform.model_train.data import StreamingWindowLoader
from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive
from vq_order_model.training.data import EventLOBWindowDataset
from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "model" / "tokenizer" / "base" / "best.pt"
WINDOW = 64
STRIDE = 16


def _make_shard(path: Path, n_events: int, *, open_price: float = 10.0, seed: int = 0) -> None:
    rng = np.random.RandomState(seed)
    events = np.zeros((n_events, 5), dtype=np.float32)
    events[:, 0] = rng.normal(0.0, 0.002, n_events).astype(np.float32)
    events[:, 1] = rng.exponential(2.0, n_events).astype(np.float32)
    events[:, 2] = rng.uniform(0.01, 2.0, n_events).astype(np.float32)
    events[:, 3] = rng.randint(0, 2, n_events).astype(np.float32)
    events[:, 4] = rng.randint(0, 2, n_events).astype(np.float32)
    lob = np.ones((n_events, 2, 10, 2), dtype=np.float32)
    for i in range(n_events):
        base = open_price * (1.0 + events[i, 0])
        lob[i, 0, :, 0] = base + 0.01 * (np.arange(10) + 1)
        lob[i, 1, :, 0] = base - 0.01 * (np.arange(10) + 1)
        lob[i, :, :, 1] = rng.randint(1, 100, (2, 10)).astype(np.float32)
    state = np.tile(
        np.array([open_price, open_price - 0.01, open_price + 0.01, 500.0, open_price, 0.0], dtype=np.float32),
        (n_events, 1),
    )
    np.savez(path, events=events, lob=lob, initial_state=state)


SHARDS = [("20240102", "000001"), ("20240103", "000002")]


def _build_tokenized_root(tmp: Path) -> Path:
    source = tmp / "shards"
    for day, code in SHARDS:
        (source / day / code).mkdir(parents=True)
        _make_shard(source / day / code / "events.npz", 600, seed=int(day[-1]))
    tokenized = tmp / "tokenized"
    tokenize_main([
        "--tokenizer", str(TOKENIZER),
        "--shards", *(str(source / day / code / "events.npz") for day, code in SHARDS),
        "--output", str(tokenized),
        "--window-size", str(WINDOW), "--stride", str(STRIDE),
        "--batch-size", "8", "--device", "cpu",
    ])
    return tokenized


def _codebook_from_root(tokenized: Path) -> int:
    manifest = json.loads((tokenized / "manifest.json").read_text(encoding="utf-8"))
    return int(manifest["codebook_size"])


class TokenizeStreamingTest(unittest.TestCase):
    def test_tokenize_then_stream_matches_inmemory(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tokenized = _build_tokenized_root(tmp)
            manifest = json.loads((tokenized / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["shards"]), 2)
            self.assertEqual(manifest["window_size"], WINDOW)
            bundle = load_tokenizer(TOKENIZER, device="cpu")
            config = get_order_ar_config("tiny", use_lob_prefix=True,
                                         codebook_size=_codebook_from_root(tokenized))
            bos = int(config.bos_token_id)
            loader = StreamingWindowLoader(tokenized, batch_size=8, window_size=WINDOW,
                                           bos_token_id=bos, shuffle_seed=0)

            # Reference: (relpath, window_index) -> (bos+codes, lob, initial_state)
            # from the in-memory EventLOBWindowDataset + released tokenizer.
            reference = {}
            for shard in sorted(manifest["shards"], key=lambda s: f"{s['day']}/{s['code']}"):
                relpath = f"{shard['day']}/{shard['code']}/windows.pt"
                path = tmp / "shards" / shard["day"] / shard["code"] / "events.npz"
                with np.load(path, allow_pickle=False) as payload:
                    events = np.asarray(payload["events"], dtype=np.float32)
                    lob = np.asarray(payload["lob"], dtype=np.float32)
                    state = np.asarray(payload["initial_state"], dtype=np.float32)
                base = EventLOBWindowDataset(events, lob, WINDOW, stride=STRIDE,
                                             initial_state=state, initial_state_mode="window")
                for i in range(len(base)):
                    item = base[i]
                    codes = bundle.encode(item["events"].unsqueeze(0), device="cpu")
                    if codes.ndim == 3:
                        codes = codes.squeeze(1)
                    reference[(relpath, i)] = (
                        torch.cat([codes.new_tensor([bos]), codes[0]]), item["lob"], item["initial_state"],
                    )

            # The loader's carry batches can span file boundaries (batches must be
            # full-size, so a file's tail rows ride into the next file's first
            # batch).  Order therefore differs from pure file-major at boundaries,
            # but every window must still be covered exactly once with identical
            # content -- check by window identity, not position.
            seen = set()
            for batch in loader:
                for rid, codes, lob, state in zip(batch["window_ids"], batch["input_ids"],
                                                  batch["lob"], batch["initial_state"]):
                    rid = (rid[0], int(rid[1]))
                    self.assertNotIn(rid, seen)
                    seen.add(rid)
                    e_codes, e_lob, e_state = reference[rid]
                    self.assertTrue(torch.equal(codes, e_codes), f"code mismatch for {rid}")
                    self.assertTrue(torch.allclose(lob, e_lob), f"lob mismatch for {rid}")
                    self.assertTrue(torch.allclose(state, e_state), f"state mismatch for {rid}")
            # world_size=1: budget truncates the tail to a multiple of batch_size
            self.assertEqual(len(seen), loader.budget)
            expected_ids = []
            for shard in sorted(manifest["shards"], key=lambda s: f"{s['day']}/{s['code']}"):
                expected_ids += [(f"{shard['day']}/{shard['code']}/windows.pt", i)
                                 for i in range(int(shard["n_windows"]))]
            self.assertEqual(seen, set(expected_ids[: loader.budget]))

    def test_streaming_ddp_partition_disjoint_and_equal(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tokenized = _build_tokenized_root(tmp)
            bos = _codebook_from_root(tokenized) + 1
            l0 = StreamingWindowLoader(tokenized, batch_size=8, window_size=WINDOW, bos_token_id=bos,
                                       rank=0, world_size=2, shuffle_seed=7)
            l1 = StreamingWindowLoader(tokenized, batch_size=8, window_size=WINDOW, bos_token_id=bos,
                                       rank=1, world_size=2, shuffle_seed=7)
            self.assertEqual(l0.num_batches_per_epoch, l1.num_batches_per_epoch)
            self.assertGreater(l0.num_batches_per_epoch, 0)

            def ordinals(loader):
                result = set()
                for relpath, _day, w_start, w_end in loader.segments:
                    file_index = loader.relpaths.index(relpath)
                    offset = int(loader.offsets[file_index])
                    result.update(range(offset + w_start, offset + w_end))
                return result

            s0, s1 = ordinals(l0), ordinals(l1)
            self.assertEqual(len(s0), l0.budget)
            self.assertEqual(len(s1), l1.budget)
            self.assertTrue(s0.isdisjoint(s1))
            self.assertEqual(len(s0 | s1), len(s0) + len(s1))

    def test_streaming_shuffle_deterministic_and_epoch_dependent(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tokenized = _build_tokenized_root(tmp)
            bos = _codebook_from_root(tokenized) + 1
            kwargs = dict(batch_size=8, window_size=WINDOW, bos_token_id=bos, rank=0, world_size=1)
            a = StreamingWindowLoader(tokenized, shuffle_seed=123, **kwargs)
            b = StreamingWindowLoader(tokenized, shuffle_seed=123, **kwargs)
            c = StreamingWindowLoader(tokenized, shuffle_seed=456, **kwargs)
            self.assertEqual([s[0] for s in a.segments], [s[0] for s in b.segments])

            def first_batch(loader):
                for batch in loader:
                    return batch["input_ids"]

            self.assertTrue(torch.equal(first_batch(a), first_batch(b)))
            order_a = [s[0] for s in a.segments]
            order_c = [s[0] for s in c.segments]
            first_c = first_batch(c)
            self.assertTrue(order_a != order_c or not torch.equal(first_batch(a), first_c))
            # within-segment shuffle depends on epoch, so epoch 1 differs from epoch 0
            a.set_epoch(1)
            self.assertFalse(torch.equal(first_batch(a), first_batch(b)))

    def test_streaming_ar_training_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tokenized = _build_tokenized_root(tmp)
            config = get_order_ar_config(
                "tiny", use_lob_prefix=True, codebook_size=_codebook_from_root(tokenized),
                lob_prefix_tokens=2, max_position_embeddings=WINDOW + 16, lob_encoder_heads=4,
            )
            loader = StreamingWindowLoader(tokenized, batch_size=4, window_size=WINDOW,
                                           bos_token_id=int(config.bos_token_id), shuffle_seed=0)
            ckpt = tmp / "ar_latest.pt"
            result = train_autoregressive(
                config, loader, epochs=1, max_steps=3, lr=1e-3,
                grad_accum_steps=2, warmup_steps=1, lr_schedule="cosine", save_every=2,
                checkpoint_path=str(ckpt), device="cpu", metadata={"streaming": True},
            )
            self.assertEqual(result["steps"], 3)
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(payload["global_step"], 3)
            self.assertIn("scheduler_state_dict", payload)
            self.assertEqual(payload["data_cursor"]["file_index"], 0)
            self.assertIn("batch_index", payload["data_cursor"])


if __name__ == "__main__":
    unittest.main()
