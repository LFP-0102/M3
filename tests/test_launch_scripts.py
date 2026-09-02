import json
import os
import subprocess
import shutil
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script, args, env):
    if not shutil.which("bash"):
        pytest.skip("bash is required for launcher tests")
    return subprocess.run(["bash", str(ROOT / script), *args], cwd=ROOT, env=env, text=True, capture_output=True)


def test_torchrun_forwards_args_and_checks_expected_world_size(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"distributed": {"expected_world_size": 2}}))
    bin_dir = tmp_path / "bin"; bin_dir.mkdir()
    (bin_dir / "torchrun").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CAPTURE\"\n")
    os.chmod(bin_dir / "torchrun", 0o755)
    env = os.environ.copy(); env.update(PATH=f"{bin_dir}:{env['PATH']}", CAPTURE=str(tmp_path / "args"))
    result = _run("scripts/launch_torchrun.sh", ["--config", str(cfg), "--nproc", "2", "--", "--lr", "0.1"], env)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args").read_text().splitlines()
    assert "--nproc_per_node=2" in args
    assert "--config" in args and str(cfg) in args
    assert "--lr" in args and "0.1" in args

    bad = _run("scripts/launch_torchrun.sh", ["--config", str(cfg), "--nproc", "1"], env)
    assert bad.returncode != 0
    assert "expected_world_size" in bad.stderr


def test_slurm_wrapper_forwards_resources(tmp_path):
    cfg = tmp_path / "c.json"; cfg.write_text("{}")
    bin_dir = tmp_path / "bin"; bin_dir.mkdir()
    (bin_dir / "sbatch").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CAPTURE\"\n")
    os.chmod(bin_dir / "sbatch", 0o755)
    env = os.environ.copy(); env.update(PATH=f"{bin_dir}:{env['PATH']}", CAPTURE=str(tmp_path / "args"))
    result = _run("scripts/submit_slurm.sh", ["--config", str(cfg), "--gpus", "4", "--partition", "gpu", "--", "--foo", "bar"], env)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args").read_text().splitlines()
    assert "--gres=gpu:4" in args and "--partition=gpu" in args
    # The sbatch template runs `srun --ntasks-per-node=1` and torchrun spawns
    # all local ranks inside that single task, so requesting more tasks per
    # node than nodes would over-allocate GPUs.
    assert "--ntasks-per-node=1" in args
    assert "--config" in args and "--foo" in args
