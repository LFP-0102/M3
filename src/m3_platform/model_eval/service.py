"""Roll out a trained AR model and evaluate generated vs. real event streams.

For each evaluation window the model is conditioned on the LOB/state strictly
before the prompt's first event, prompted with ``--prompt-tokens`` real tokens,
and generates ``--gen-tokens`` tokens.  Both the real continuation and the
generated continuation are replayed through the paper-style matching engine
(starting from the same book), so all trajectory metrics share one initial state.

Events are PAPER-encoded (action 1=add/0=cancel, side 1=bid/0=ask); the replay
goes through ``MatchingEngine.replay_paper_events`` so the engine's internal
ADD=0/CANCEL=1, BUY=0/SELL=1 constants are converted at the boundary.
"""

from __future__ import annotations

import argparse
import json
import typing as tp
from pathlib import Path

import numpy as np
import torch

from vq_order_model.evaluation.matching_engine import MatchingEngine
from vq_order_model.evaluation.metrics import compare_distributions, evaluate_trajectories, stylized_facts
from vq_order_model.rollout_lob.cached_lob_rollout import (
    CachedLobRolloutConfig,
    LobConditioning,
    TorchCachedLobRollout,
)
from vq_order_model.training.data import clip_event_features
from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer
from m3_platform.data_pipeline.parquet_io import ParquetDatasetReader


def feature_margins(real: np.ndarray, generated: np.ndarray) -> dict[str, dict]:
    """Feature-level distribution compare that does not depend on mid movement."""

    def subset(events: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return events[mask] if mask.any() else np.zeros((0, 5), dtype=np.float32)

    real_add, gen_add = subset(real, real[:, 3] == 1), subset(generated, generated[:, 3] == 1)
    report: dict[str, dict] = {
        "add_fraction": {"real": float((real[:, 3] == 1).mean()), "generated": float((generated[:, 3] == 1).mean())},
        "buy_fraction_among_adds": {
            "real": float(real_add[:, 4].mean()) if len(real_add) else 0.0,
            "generated": float(gen_add[:, 4].mean()) if len(gen_add) else 0.0,
        },
    }
    for name, x, y in (
        ("relative_open_price(adds)", real_add[:, 0], gen_add[:, 0]),
        ("log_volume(adds)", real_add[:, 1], gen_add[:, 1]),
        ("delta_time_seconds", real[:, 2], generated[:, 2]),
    ):
        if x.size and y.size:
            report[name] = compare_distributions(x, y)
        else:
            report[name] = {"ks": float("nan"), "wasserstein": float("nan"), "note": "empty side"}
    return report


def spread_stats(snapshots: np.ndarray) -> dict[str, float]:
    best_ask = snapshots[:, 0, 0, 0]
    best_bid = snapshots[:, 1, 0, 0]
    spread = best_ask - best_bid
    spread = spread[np.isfinite(spread) & (spread > 0)]
    if spread.size == 0:
        return {"mean": float("nan"), "median": float("nan")}
    return {"mean": float(spread.mean()), "median": float(np.median(spread))}


def window_degeneracy(real_mid: np.ndarray, generated_mid: np.ndarray, *, tick_size: float = 0.01) -> tuple[bool, list[str]]:
    """Identify windows where trajectory metrics are not scientifically informative."""
    reasons: list[str] = []
    for label, values in (("real", real_mid), ("generated", generated_mid)):
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0 or not np.isfinite(values).all():
            reasons.append(f"{label}_mid_missing_or_nonfinite")
        elif np.ptp(values) < float(tick_size):
            reasons.append(f"{label}_mid_movement_below_one_tick")
    return bool(reasons), reasons


def evaluate_window(rollout: TorchCachedLobRollout, bundle, shard: dict, start: int, prompt_len: int, gen_len: int, device: str) -> dict:
    events = shard["events"]
    lob = shard["lob"]
    state = shard["initial_state"]
    end = start + prompt_len + gen_len
    if end > len(events):
        raise ValueError("window exceeds shard length")
    prompt_ids = bundle.encode(events[start : start + prompt_len], device=device)
    if prompt_ids.ndim == 3:
        prompt_ids = prompt_ids.squeeze(0)
    prompt_ids = prompt_ids.cpu().numpy().astype(np.int64)

    conditioning = LobConditioning(lob=lob[start], initial_state_float=state[start])
    _prompt_out, generated_ids, generation_metrics = rollout.generate_ids_batched(prompt_ids, conditioning)
    generated = rollout.decode_ids(generated_ids)
    if generated.ndim == 3:
        generated = generated[0]
    if not np.isfinite(generated).all():
        raise ValueError("generated events contain non-finite values")

    real_slice = events[start:end]
    engine_real = MatchingEngine(lob[start], state[start])
    real_result = engine_real.replay_paper_events(real_slice)
    engine_generated = MatchingEngine(lob[start], state[start])
    generated_result = engine_generated.replay_paper_events(generated)

    real_tail = real_result.mid_prices[prompt_len:]
    generated_tail = generated_result.mid_prices
    degenerate, degeneracy_reasons = window_degeneracy(real_tail, generated_tail)
    real_spread = spread_stats(real_result.snapshots[prompt_len:])
    generated_spread = spread_stats(generated_result.snapshots)
    if not np.isfinite(real_spread["mean"]):
        degenerate, degeneracy_reasons = True, [*degeneracy_reasons, "real_spread_unavailable"]
    if not np.isfinite(generated_spread["mean"]):
        degenerate, degeneracy_reasons = True, [*degeneracy_reasons, "generated_spread_unavailable"]
    trajectory = evaluate_trajectories(real_tail, generated_tail)
    report = {
        "start": int(start),
        "degenerate": degenerate,
        "degeneracy_reasons": degeneracy_reasons,
        "trajectory": trajectory,
        "real_stylized_facts": stylized_facts(real_tail),
        "generated_stylized_facts": stylized_facts(generated_tail),
        "features": feature_margins(real_slice[prompt_len:], generated),
        "spread": {"real": real_spread, "generated": generated_spread},
        "execution": {
            "real_filled_fraction": float(real_result.filled_volume.sum() / max(np.expm1(real_slice[:, 1]).sum(), 1e-9)),
            "generated_filled_fraction": float(generated_result.filled_volume.sum() / max(np.expm1(generated[:, 1]).sum(), 1e-9)),
        },
        "generation": generation_metrics,
        "mids": {"real": real_tail.tolist(), "generated": generated_tail.tolist()},
    }
    return report


def aggregate(reports: list[dict]) -> dict:
    valid_reports = [report for report in reports if not bool(report.get("degenerate", False))]

    def mean_over(key_path: str) -> float:
        values = []
        for report in valid_reports:
            node: object = report
            for part in key_path.split("."):
                node = node[part]  # type: ignore[index]
            value = float(node)  # type: ignore[arg-type]
            if np.isfinite(value):
                values.append(value)
        return float(np.mean(values)) if values else float("nan")

    return {
        "windows": len(reports),
        "windows_total": len(reports),
        "windows_valid": len(valid_reports),
        "degenerate_windows": len(reports) - len(valid_reports),
        "ks_horizon1": mean_over("trajectory.1.ks"),
        "wasserstein_horizon1": mean_over("trajectory.1.wasserstein"),
        "real_abs_return_autocorr": mean_over("real_stylized_facts.absolute_return_autocorrelation"),
        "generated_abs_return_autocorr": mean_over("generated_stylized_facts.absolute_return_autocorrelation"),
        "real_kurtosis": mean_over("real_stylized_facts.kurtosis"),
        "generated_kurtosis": mean_over("generated_stylized_facts.kurtosis"),
        "add_fraction_real": mean_over("features.add_fraction.real"),
        "add_fraction_generated": mean_over("features.add_fraction.generated"),
        "ks_rel_price_adds": mean_over("features.relative_open_price(adds).ks"),
        "ks_log_volume_adds": mean_over("features.log_volume(adds).ks"),
        "ks_delta_time": mean_over("features.delta_time_seconds.ks"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate + evaluate M3 rollouts against real data.")
    parser.add_argument("--shards", nargs="+", required=True, help="Test shards (globs/paths of events.npz).")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--ar-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-clip", type=Path, default=None,
                        help="feature_clip.npz written by train.py; defaults to <ar-checkpoint>/../feature_clip.npz. "
                             "Evaluation events must be clipped with the TRAIN statistics.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-windows", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--gen-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    shard_paths: list[Path] = []
    for pattern in args.shards:
        matches = sorted(Path().glob(pattern)) if not Path(pattern).exists() else [Path(pattern)]
        shard_paths.extend(m for m in matches if m.is_file() and m not in shard_paths)
    if not shard_paths:
        raise FileNotFoundError(f"no shards matched {args.shards}")

    # Keep only lightweight references in memory.  Full event/Lob arrays are
    # loaded one shard at a time during rollout so large test sets do not cause
    # evaluation to scale linearly with the number of shards.
    shard_refs: list[dict[str, tp.Any]] = []

    def _load_shard(path: Path) -> dict[str, np.ndarray]:
        if path.suffix.lower() == ".parquet":
            payload = next(ParquetDatasetReader(path.parent).iter_shards([path.name]))
            return {
                "events": np.asarray(payload["events"], dtype=np.float32),
                "lob": np.asarray(payload["lob"], dtype=np.float32),
                "initial_state": np.asarray(payload["initial_state"], dtype=np.float32),
            }
        with np.load(path, allow_pickle=False) as payload:
            return {
                "events": np.asarray(payload["events"], dtype=np.float32),
                "lob": np.asarray(payload["lob"], dtype=np.float32),
                "initial_state": np.asarray(payload["initial_state"], dtype=np.float32),
            }

    for path in shard_paths:
        probe = _load_shard(path)
        shard_refs.append({
            "path": path,
            "name": f"{path.parent.name}/{path.parent.parent.name}",
            "length": len(probe["events"]),
        })

    clip_path = args.feature_clip or (args.ar_checkpoint.parent / "feature_clip.npz")
    if clip_path.exists():
        with np.load(clip_path) as stats:
            lower, upper = np.asarray(stats["lower"]), np.asarray(stats["upper"])
        if lower.shape[0] != 3:
            raise ValueError(f"feature clip must contain 3 repro features, got {lower.shape[0]}; provide a mapped clip file")
        print(f"[eval] applied train feature clip from {clip_path}")
    else:
        print(f"[eval][warn] feature clip {clip_path} not found; encoding unclipped events (may mismatch training)")

    bundle = load_tokenizer(args.tokenizer, device=args.device)
    rollout = TorchCachedLobRollout(
        CachedLobRolloutConfig(
            checkpoint=str(args.ar_checkpoint),
            tokenizer_checkpoint=str(args.tokenizer),
            device=args.device,
            dtype="fp32",
            tokenizer_device=args.device,
            max_tokens=args.gen_tokens,
            temperature=args.temperature,
            decoder_batch_size=1,
            generation_batch_size=1,
            seed=args.seed,
            prepend_bos_for_model=True,
        )
    )

    span = args.prompt_tokens + args.gen_tokens
    windows: list[tuple[int, int]] = []  # (shard_index, start)
    per_shard = max(1, int(np.ceil(args.num_windows / max(1, len(shard_refs)))))
    for shard_index, ref in enumerate(shard_refs):
        length = int(ref["length"])
        name = str(ref["name"])
        if length < span + 32:
            print(f"[eval] skipping {name}: only {length} events")
            continue
        starts = np.linspace(args.prompt_tokens, length - span, per_shard).astype(int)
        for start in starts:
            windows.append((shard_index, int(start)))
    # Round-robin selection keeps the requested total exact when possible and
    # avoids silently returning floor(num_windows / num_shards) per shard.
    if len(windows) > args.num_windows:
        by_shard = {index: [item for item in windows if item[0] == index] for index in range(len(shard_refs))}
        selected: list[tuple[int, int]] = []
        while len(selected) < args.num_windows and any(by_shard.values()):
            for index in range(len(shard_refs)):
                if by_shard[index] and len(selected) < args.num_windows:
                    selected.append(by_shard[index].pop(0))
        windows = selected

    reports = []
    for index, (shard_index, start) in enumerate(windows):
        ref = shard_refs[shard_index]
        name = str(ref["name"])
        shard = _load_shard(ref["path"])
        if clip_path.exists():
            shard["events"] = clip_event_features(shard["events"], lower, upper)
        print(f"[eval] window {index + 1}/{len(windows)}: {name} @ {start}")
        report = evaluate_window(rollout, bundle, shard, start, args.prompt_tokens, args.gen_tokens, args.device)
        report["shard"] = name
        reports.append(report)

    summary = aggregate(reports)
    summary["temperature"] = args.temperature
    summary["seed"] = args.seed

    plot_paths: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = out / "plots"
        plot_dir.mkdir(exist_ok=True)
        for index, report in enumerate(reports):
            figure, axis = plt.subplots(figsize=(10, 4))
            real = np.asarray(report["mids"]["real"], dtype=np.float64)
            generated = np.asarray(report["mids"]["generated"], dtype=np.float64)
            if np.all(real == real[0]) and np.all(generated == generated[0]):
                print(f"[eval][warn] window {index}: real and generated mid-prices are both constant; metrics are degenerate")
            axis.plot(np.arange(len(real)), real, label="real", color="#1f77b4")
            axis.plot(np.arange(len(generated)), generated, label="generated", color="#d62728", alpha=0.85)
            axis.set_title(f"{report['shard']} @ {report['start']}  (KS h1={report['trajectory']['1']['ks']:.4f})")
            axis.set_xlabel("event")
            axis.set_ylabel("mid price (yuan)")
            axis.legend()
            figure.tight_layout()
            path = plot_dir / f"window_{index:02d}.png"
            figure.savefig(path, dpi=140)
            plt.close(figure)
            plot_paths.append(str(path))
    except ImportError:
        print("[eval] matplotlib unavailable; skipping plots")

    payload = {
        "summary": summary,
        "config": {
            "shards": shard_names,
            "tokenizer": str(args.tokenizer),
            "ar_checkpoint": str(args.ar_checkpoint),
            "prompt_tokens": args.prompt_tokens,
            "gen_tokens": args.gen_tokens,
            "num_windows": args.num_windows,
        },
        "windows": reports,
        "plots": plot_paths,
    }
    (out / "evaluation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
