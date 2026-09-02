#!/usr/bin/env bash
# Train the M3 tokenizer + AR model on a multi-GPU server.
#
# Prerequisites (server, once):
#   pip install -e .          # installs m3_platform + vq_order_model (top-level)
#
# Usage:
#   scripts/train_server.sh [--nproc <N>] [--config <path>] [-- m3-train args...]
#
# Examples:
#   # streaming (large model, bf16, 8 GPUs)
#   scripts/train_server.sh --nproc 8 --config configs/small_repro.json -- \
#       --tokenized-root /data/m3/tokenized --model-size large \
#       --mixed-precision bf16 --lr-schedule cosine --save-every 500
#
#   # single-GPU resume
#   scripts/train_server.sh --nproc 1 --config configs/small_repro.json -- \
#       --resume-path /data/m3/out/train/ar_latest.pt
#
# The train service reads RANK/WORLD_SIZE/LOCAL_RANK from torchrun and calls
# torch.distributed.init_process_group(backend="nccl") when WORLD_SIZE > 1.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPROC=1
CONFIG="configs/small_repro.json"
M3_TRAIN_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nproc) NPROC="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --) shift; M3_TRAIN_ARGS=("$@"); break ;;
    *) echo "unknown option: $1" >&2; echo "usage: $0 [--nproc N] [--config path] [-- m3-train args...]" >&2; exit 2 ;;
  esac
done

exec "$ROOT/scripts/launch_torchrun.sh" --nproc "$NPROC" --config "$CONFIG" -- "${M3_TRAIN_ARGS[@]}"
