#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
CONFIG=""; NPROC="${NPROC_PER_NODE:-1}"; MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"; MASTER_PORT="${MASTER_PORT:-}"; ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2;;
    --nproc|--nproc-per-node) NPROC="$2"; shift 2;;
    --master-addr) MASTER_ADDR="$2"; shift 2;;
    --master-port) MASTER_PORT="$2"; shift 2;;
    --) shift; ARGS=("$@"); break;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[[ -n "$CONFIG" ]] || { echo "--config is required" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 2; }
[[ "$NPROC" =~ ^[1-9][0-9]*$ ]] || { echo "nproc must be a positive integer" >&2; exit 2; }
EXPECTED=$(python - "$CONFIG" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.suffix.lower()=='.json' else __import__('yaml').safe_load(p.read_text())
v=(d or {}).get('distributed',{}).get('expected_world_size'); print('' if v is None else v)
PY
)
if [[ -n "$EXPECTED" && "$EXPECTED" != "$NPROC" && "${ALLOW_WORLD_SIZE_CHANGE:-0}" != "1" ]]; then
  echo "nproc=$NPROC does not match configured expected_world_size=$EXPECTED" >&2; exit 2
fi
if [[ -z "$MASTER_PORT" ]]; then MASTER_PORT=$(python - <<'PY'
import socket
s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()
PY
); fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec torchrun --nproc_per_node="$NPROC" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" -m m3_platform.cli.train --config "$CONFIG" "${ARGS[@]}"
