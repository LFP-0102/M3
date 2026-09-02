from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vq_order_model.ar_model_w_lob.config import get_order_ar_config
from vq_order_model.training.ar_train import train_autoregressive
from vq_order_model.training.data import EventLOBWindowDataset, load_training_npz
from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the M3 LOB-conditioned autoregressive model.")
    parser.add_argument("--data", required=True, help="NPZ containing events, lob and optional initial_state.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "base" / "best.pt"), help="Tokenizer checkpoint used to encode events into code ids.")
    parser.add_argument("--model-size", default="tiny")
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", default=None, help="Existing AR checkpoint to resume from.")
    parser.add_argument("--initial-state-mode", choices=("window", "file_proxy"), default="window")
    args = parser.parse_args()
    payload = load_training_npz(args.data)
    if "lob" not in payload:
        raise ValueError("AR training requires an NPZ 'lob' array with shape [N,2,10,2]")
    if "initial_state" not in payload:
        raise ValueError("AR training requires an 'initial_state' array; dummy state is not paper-compatible")
    dataset = EventLOBWindowDataset(payload["events"], payload["lob"], args.window_size, initial_state=payload["initial_state"], initial_state_mode=args.initial_state_mode)
    raw_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    tokenizer = load_tokenizer(args.tokenizer, device=args.device) if args.tokenizer else None
    config = get_order_ar_config(
        args.model_size,
        use_lob_prefix=True,
        codebook_size=(tokenizer.config.codebook_size if tokenizer is not None else 32768),
    )

    def batches():
        for batch_index, batch in enumerate(raw_loader):
            events = batch["events"]
            if tokenizer is None:
                input_ids = torch.round(events[..., 0]).to(torch.long).remainder(config.codebook_size)
            else:
                input_ids = tokenizer.encode(events, device=args.device)
                if input_ids.ndim == 3:
                    input_ids = input_ids.squeeze(0)
            if config.bos_token_id is not None:
                bos = torch.full((input_ids.shape[0], 1), config.bos_token_id, dtype=torch.long)
                input_ids = torch.cat([bos, input_ids.cpu()], dim=1)
            yield {"input_ids": input_ids, "lob": batch["lob"], "initial_state": batch.get("initial_state", torch.ones(events.shape[0], 6)),
                   "data_cursor": {"file": str(Path(args.data).resolve()), "batch_index": batch_index}}

    result = train_autoregressive(
        config,
        batches(),
        epochs=args.epochs,
        max_steps=args.max_steps,
        device=args.device,
        checkpoint_path=args.output,
        resume_path=args.resume,
        metadata={"data": str(Path(args.data).resolve()), "model_size": args.model_size},
    )
    print({"steps": result["steps"], "loss": result["last"].get("loss")})


if __name__ == "__main__":
    main()
