#!/usr/bin/env bash
#SBATCH --job-name=m3-train
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec srun --ntasks-per-node=1 "$ROOT/scripts/launch_torchrun.sh" "$@"
