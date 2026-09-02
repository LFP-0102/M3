from __future__ import annotations

import argparse
from pathlib import Path
import sys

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
    parser = argparse.ArgumentParser(description="Train M3 AR sequentially over ordered monthly NPZ data.")
    parser.add_argument("--data-root", required=True, type=Path, help="Processed root containing YYYYMMDD/stock/m3_proxy.npz.")
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "base" / "best.pt"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--months", nargs="+", required=True, help="Months in YYYY-MM or YYYYMM form, in desired order.")
    parser.add_argument("--model-size", default="tiny")
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--initial-state-mode", choices=("window", "file_proxy"), default="window")
    parser.add_argument("--resume", default=None, help="latest.pt to resume; exact file/batch cursor is used when present.")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer, device=args.device)
    config = get_order_ar_config(args.model_size, use_lob_prefix=True, codebook_size=tokenizer.config.codebook_size)
    files: list[tuple[str, str, Path]] = []
    for raw_month in args.months:
        month = raw_month.replace("-", "")
        for path in sorted(args.data_root.glob(f"{month}??/*/m3_proxy.npz")):
            files.append((month, str(path.parent.name), path))
    if not files:
        raise FileNotFoundError("no m3_proxy.npz files matched requested months")

    def batches():
        for file_index, (month, code, path) in enumerate(files):
            payload = load_training_npz(path)
            dataset = EventLOBWindowDataset(payload["events"], payload["lob"], args.window_size,
                                            initial_state=payload.get("initial_state"),
                                            initial_state_mode=args.initial_state_mode)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
            for batch_index, batch in enumerate(loader):
                ids = tokenizer.encode(batch["events"], device=args.device)
                if ids.ndim == 3:
                    ids = ids.squeeze(0)
                bos = torch.full((ids.shape[0], 1), config.bos_token_id, dtype=torch.long)
                yield {"input_ids": torch.cat([bos, ids.cpu()], dim=1), "lob": batch["lob"],
                       "initial_state": batch["initial_state"],
                       "data_cursor": {"file_index": file_index, "file": str(path), "batch_index": batch_index},
                       "month": month, "code": code}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest = args.output_dir / "latest.pt"
    monthly = args.output_dir / "monthly"
    monthly.mkdir(parents=True, exist_ok=True)
    result = train_autoregressive(
        config, batches(), epochs=args.epochs, max_steps=args.max_steps, device=args.device,
        checkpoint_path=latest, resume_path=args.resume,
        monthly_checkpoint_path=monthly / f"{args.months[-1].replace('-', '')}.pt",
        metadata={"months": args.months, "current_month": args.months[-1], "event_mode": "proxy_events", "initial_state_mode": args.initial_state_mode},
    )
    print({"steps": result["steps"], "loss": result["last"].get("loss"), "latest": str(latest)})


if __name__ == "__main__":
    main()
