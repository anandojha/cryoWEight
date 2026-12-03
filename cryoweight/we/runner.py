"""WESTPA execution helpers for local multi-worker runs and SLURM submission."""

import os
import re
import subprocess
import time
from pathlib import Path

import h5py


def westpa_done(run_dir, n_iterations):
    """True when west.h5 exists and holds all requested subiterations."""
    path = Path(run_dir) / "west.h5"
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as handle:
            return int(handle.attrs["west_current_iteration"]) > int(n_iterations)
    except Exception:
        return False


def detect_n_gpus():
    """Count visible NVIDIA GPUs via nvidia-smi, falling back to 1."""
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if lines:
            return len(lines)
    return 1


def run_westpa_local(run_dir, n_workers=4, needs_init=True):
    """Initialize (when needed) and run WESTPA locally with the processes work manager."""
    run_dir = str(run_dir)
    if needs_init:
        subprocess.run(["bash", "init.sh"], cwd=run_dir, check=True)
    subprocess.run(
        [
            "bash",
            "-c",
            f"source env.sh && w_run --n-workers {int(n_workers)} --work-manager processes",
        ],
        cwd=run_dir,
        check=True,
    )


def run_westpa_slurm(run_dir, ssh_host, tag="run"):
    """Initialize WESTPA, submit submit_WE.sh over SSH, and wait for job completion."""
    run_dir = str(run_dir)
    subprocess.run(["bash", "init.sh"], cwd=run_dir, check=True)
    submit = subprocess.run(
        ["ssh", ssh_host, f"cd {os.path.abspath(run_dir)} && sbatch submit_WE.sh"],
        capture_output=True,
        text=True,
        check=True,
    )
    job_id = re.search(r"Submitted batch job (\d+)", submit.stdout).group(1)
    print(f"{tag}: submitted job {job_id}")
    misses = 0
    while True:
        s = subprocess.run(
            ["ssh", ssh_host, "squeue", "-j", job_id], capture_output=True, text=True
        )
        if s.returncode != 0:
            misses += 1
            if misses > 5:
                raise RuntimeError(f"squeue failed {misses} times in a row: {s.stderr.strip()}")
            time.sleep(60)
            continue
        misses = 0
        if job_id not in s.stdout:
            print(f"{tag}: job {job_id} finished")
            break
        time.sleep(60)
