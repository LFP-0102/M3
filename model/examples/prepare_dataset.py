from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vq_order_model.training.data import validate_training_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack standardized M3 training arrays into an NPZ archive.")
    parser.add_argument("--events", required=True, help=".npy events array with shape [N,5].")
    parser.add_argument("--lob", help="Optional .npy LOB array with shape [N,2,10,2].")
    parser.add_argument("--initial-state", help="Optional .npy initial state array with shape [N,6].")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    events = np.asarray(np.load(args.events), dtype=np.float32)
    lob = None if args.lob is None else np.asarray(np.load(args.lob), dtype=np.float32)
    validate_training_arrays(events, lob)
    payload = {"events": events}
    if lob is not None:
        payload["lob"] = lob
    if args.initial_state is not None:
        state = np.asarray(np.load(args.initial_state), dtype=np.float32)
        if state.ndim != 2 or state.shape[0] != events.shape[0]:
            raise ValueError(f"initial_state must have shape [N, n_state], got {tuple(state.shape)}")
        payload["initial_state"] = state
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print({key: list(value.shape) for key, value in payload.items()})


if __name__ == "__main__":
    main()
