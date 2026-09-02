from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vq_order_model.evaluation.matching_engine import MatchingEngine
from vq_order_model.evaluation.metrics import evaluate_trajectories, stress_events, stylized_facts


def _load_events(path: str) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        return loaded
    if "events" not in loaded:
        raise KeyError(f"{path} must contain an 'events' array")
    return np.asarray(loaded["events"], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay M3 events and compute paper-style diagnostics.")
    parser.add_argument("--real", required=True, help="Real events .npy or .npz")
    parser.add_argument("--generated", required=True, help="Generated events .npy or .npz")
    parser.add_argument("--lob", required=True, help="Initial LOB .npy with shape [2,10,2]")
    parser.add_argument("--initial-state", required=True, help="Initial state .npy")
    parser.add_argument("--output", required=True)
    parser.add_argument("--stress-intensity", type=float, default=0.5)
    args = parser.parse_args()
    real_events = _load_events(args.real)
    generated_events = _load_events(args.generated)
    lob = np.asarray(np.load(args.lob), dtype=np.float32)
    state = np.asarray(np.load(args.initial_state), dtype=np.float32)
    real_result = MatchingEngine(lob, state).replay(real_events)
    generated_result = MatchingEngine(lob, state).replay(generated_events)
    report = evaluate_trajectories(real_result.mid_prices, generated_result.mid_prices)
    report["real_stylized_facts"] = stylized_facts(real_result.mid_prices)
    report["generated_stylized_facts"] = stylized_facts(generated_result.mid_prices)
    stressed = stress_events(generated_events, side=0, intensity=args.stress_intensity)
    stressed_result = MatchingEngine(lob, state).replay(stressed)
    report["buy_stress"] = {"intensity": args.stress_intensity, "final_mid_shift": float(stressed_result.mid_prices[-1] - generated_result.mid_prices[-1])}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
