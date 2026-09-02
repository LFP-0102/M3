# Task 6 report

Implemented portable distributed launchers:

- `scripts/launch_torchrun.sh` validates required config, forwards nproc/master address/port and user arguments, checks `distributed.expected_world_size`, and delegates all training to `m3_platform.cli.train`.
- `scripts/submit_slurm.sh` forwards GPU, node, partition, and task resources to `sbatch` and invokes the shared launcher through `srun`.
- `scripts/slurm/m3_train.sbatch` is a minimal reusable template with no duplicated training logic.
- `scripts/train_server.sh` now delegates to the portable launcher.
- Added fake-executable tests for argument forwarding and world-size mismatch behavior.

Validation: `python -m pytest tests/test_launch_scripts.py -q` (2 skipped on Windows because bash is unavailable; tests execute on Linux/Slurm hosts).
