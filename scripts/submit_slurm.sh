#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
CONFIG=""; GPUS="${GPUS:-1}"; PARTITION="${PARTITION:-}"; NODES="${NODES:-1}"; NTPN="${NTASKS_PER_NODE:-}"; ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --partition) PARTITION="$2"; shift 2;; --nodes) NODES="$2"; shift 2;; --ntasks-per-node) NTPN="$2"; shift 2;; --) shift; ARGS=("$@"); break;; *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[[ -n "$CONFIG" ]] || { echo "--config is required" >&2; exit 2; }
[[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "gpus must be a positive integer" >&2; exit 2; }
[[ "$NODES" =~ ^[1-9][0-9]*$ ]] || { echo "nodes must be a positive integer" >&2; exit 2; }
[[ -n "$NTPN" ]] || NTPN=1
[[ "$NTPN" =~ ^[1-9][0-9]*$ ]] || { echo "ntasks-per-node must be a positive integer" >&2; exit 2; }
SBATCH_ARGS=("--gres=gpu:$GPUS" "--nodes=$NODES" "--ntasks-per-node=$NTPN"); [[ -n "$PARTITION" ]] && SBATCH_ARGS+=("--partition=$PARTITION")
exec sbatch "${SBATCH_ARGS[@]}" "${SBATCH_TEMPLATE:-$ROOT/scripts/slurm/m3_train.sbatch}" --config "$CONFIG" --nproc "$GPUS" -- "${ARGS[@]}"
