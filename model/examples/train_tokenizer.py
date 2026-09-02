from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vq_order_model.training.data import EventWindowDataset, clip_event_features, compute_feature_clip_stats, load_training_npz
from vq_order_model.training.tokenizer_train import train_tokenizer
from vq_order_model.vq_tokenizer2.config import Tokenizer2Config
from vq_order_model.vq_tokenizer2.model import TickAwareVQOrderTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the M3 VQ order tokenizer.")
    parser.add_argument("--data", required=True, help="NPZ containing events [N,5].")
    parser.add_argument("--output", required=True, help="Checkpoint path.")
    parser.add_argument("--window-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    payload = load_training_npz(args.data)
    lower, upper = compute_feature_clip_stats(payload["events"])
    events = clip_event_features(payload["events"], lower, upper)
    dataset = EventWindowDataset(events, args.window_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    config = Tokenizer2Config(
        seq_len=args.window_size,
        max_seq_len=args.window_size,
        d_model=384,
        ff_dim=1536,
        n_layers=3,
        n_heads=6,
        latent_dim=128,
        codebook_size=32768,
    )
    model = TickAwareVQOrderTokenizer(config)
    result = train_tokenizer(model, loader, epochs=args.epochs, max_steps=args.max_steps, device=args.device, checkpoint_path=args.output)
    print({"steps": result["steps"], "loss": result["last"].get("loss")})


if __name__ == "__main__":
    main()
