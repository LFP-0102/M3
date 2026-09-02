"""Offline tokenize stage: prepared event shards -> per-shard code-window files.

For each (day, code) shard this writes ``<output>/<day>/<code>/windows.pt`` with

    codes           [N, window_size] int64    raw tokenizer codes (no BOS)
    lob             [N, 2, 10, 2]   float32   window-start LOB (side=ask/bid)
    initial_state   [N, 6]          float32   window-start state vector
    day / code      str                      tag for resume cursors / month

Windows are cut with the same ``EventLOBWindowDataset`` class the in-memory AR
path uses, and ``bundle.encode`` applies the tokenizer's own frozen feature
clip, so the streaming AR loader sees exactly the windows the in-memory path
would have built. One shard is loaded/encoded/written at a time, so memory stays
bounded to roughly one shard's windows regardless of corpus size. The output
manifest records the tokenizer path and per-shard window counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vq_order_model.training.data import EventLOBWindowDataset
from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer
from m3_platform.data_pipeline.parquet_io import ParquetDatasetReader


def expand_shards(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path().glob(pattern)) if not Path(pattern).exists() else [Path(pattern)]
        for match in matches:
            if match.is_file() and match not in files:
                files.append(match)
    if not files:
        raise FileNotFoundError(f"no shard files matched: {patterns}")
    return files


def _partition_tags(path: Path) -> tuple[str, str]:
    """Extract day/code from canonical Hive-style path components."""
    parts = path.parts
    day = next((p.split("=", 1)[1] for p in parts if p.startswith("day=")), None)
    code = next((p.split("=", 1)[1] for p in parts if p.startswith("code=")), None)
    if day is None or code is None:
        # Legacy NPZ tree fallback: <day>/<code>/events.npz
        if len(parts) >= 3:
            return parts[-3], parts[-2]
        raise ValueError(f"cannot derive day/code from shard path: {path}")
    return day, code


def tokenize_shard(
    bundle,
    path: Path,
    *,
    window_size: int,
    stride: int,
    batch_size: int,
    device: str,
) -> dict:
    if path.suffix.lower() == ".parquet":
        payload = next(ParquetDatasetReader(path.parent).iter_shards([path.name]))
        events = np.asarray(payload["events"], dtype=np.float32)
        lob = np.asarray(payload["lob"], dtype=np.float32)
        initial_state = np.asarray(payload["initial_state"], dtype=np.float32)
    else:
        with np.load(path, allow_pickle=False) as payload:
            events = np.asarray(payload["events"], dtype=np.float32)
            lob = np.asarray(payload["lob"], dtype=np.float32)
            initial_state = np.asarray(payload["initial_state"], dtype=np.float32)
    dataset = EventLOBWindowDataset(
        events, lob, window_size, stride=stride, initial_state=initial_state, initial_state_mode="window"
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    code_chunks: list[torch.Tensor] = []
    for batch in loader:
        codes = bundle.encode(batch["events"], device=device)
        if codes.ndim == 3:
            codes = codes.squeeze(1)
        code_chunks.append(codes.cpu().to(torch.int64))
    codes = torch.cat(code_chunks, dim=0)
    starts = np.asarray(dataset.starts, dtype=np.int64)
    return {
        "codes": codes,
        "lob": np.ascontiguousarray(lob[starts], dtype=np.float32),
        "initial_state": np.ascontiguousarray(initial_state[starts], dtype=np.float32),
        "n_windows": int(len(starts)),
        "n_events": int(len(events)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize prepared shards into code-window files for streaming AR training.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Tokenzier checkpoint (released base or locally trained).")
    parser.add_argument("--shards", nargs="+", required=True, help="Globs or paths of prepared events.npz shards.")
    parser.add_argument("--output", type=Path, required=True, help="Root of the tokenized window tree.")
    parser.add_argument("--dataset-manifest", type=Path, default=None,
                        help="Canonical dataset manifest to propagate into tokenized metadata.")
    parser.add_argument("--window-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    bundle = load_tokenizer(args.tokenizer, device=args.device)
    if bundle.feature_clip is None:
        raise ValueError(f"{args.tokenizer} has no feature_clip; encoding would not match its training distribution.")

    shard_paths = expand_shards(args.shards)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "m3_code_window_v1",
        "tokenizer": str(args.tokenizer),
        "codebook_size": int(bundle.config.codebook_size),
        "window_size": args.window_size,
        "stride": args.stride,
        "feature_clip": bundle.feature_clip.to_dict(),
        "shards": [],
    }
    if args.dataset_manifest is not None:
        source_manifest = json.loads(args.dataset_manifest.read_text(encoding="utf-8"))
        for key in ("schema_version", "event_mode", "manifest_hash", "dataset_content_hash"):
            if source_manifest.get(key) is not None:
                manifest[key] = source_manifest[key]
    for path in shard_paths:
        day, code = _partition_tags(path)
        destination = args.output / day / code / "windows.pt"
        if destination.exists() and not args.overwrite:
            print(f"[tokenize] skipping existing {destination}")
            continue
        result = tokenize_shard(
            bundle, path, window_size=args.window_size, stride=args.stride,
            batch_size=args.batch_size, device=args.device,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "codes": result["codes"],
                "lob": torch.as_tensor(result["lob"]),
                "initial_state": torch.as_tensor(result["initial_state"]),
                "day": day,
                "code": code,
            },
            destination,
        )
        manifest["shards"].append({"day": day, "code": code, "n_windows": result["n_windows"], "n_events": result["n_events"]})
        print(f"[tokenize] {day}/{code}: {result['n_windows']} windows from {result['n_events']} events -> {destination}")

    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(int(shard["n_windows"]) for shard in manifest["shards"])
    print(f"[tokenize] {len(manifest['shards'])} shards, {total} windows total -> {args.output}")


if __name__ == "__main__":
    main()
