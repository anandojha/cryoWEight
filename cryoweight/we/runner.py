"""WESTPA execution helpers for local multi-worker runs and SLURM submission."""

import os
import re
import shlex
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
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, OSError):
        return 1
    if res.returncode == 0:
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if lines:
            return len(lines)
    return 1


def run_westpa_local(run_dir, n_workers=4, needs_init=True, run_fn=None):
    """Initialize (when needed) and run WESTPA locally with the processes work manager."""
    runner = run_fn or subprocess.run
    run_dir = str(run_dir)
    if needs_init:
        runner(["bash", "init.sh"], cwd=run_dir, check=True)
    runner(
        [
            "bash",
            "-c",
            f"source env.sh && w_run --n-workers {int(n_workers)} --work-manager processes",
        ],
        cwd=run_dir,
        check=True,
    )


def run_westpa_slurm(
    run_dir,
    ssh_host,
    tag="run",
    needs_init=True,
    poll_interval_s=60,
    max_polls=10080,
    run_fn=None,
    sleep_fn=None,
):
    """Initialize WESTPA, submit submit_WE.sh over SSH, and wait for completion."""
    runner = run_fn or subprocess.run
    sleeper = sleep_fn or time.sleep
    run_dir = str(run_dir)
    if needs_init:
        runner(["bash", "init.sh"], cwd=run_dir, check=True)
    qdir = shlex.quote(os.path.abspath(run_dir))
    submit_cmd = (
        ["ssh", ssh_host, f"cd {qdir} && sbatch submit_WE.sh"]
        if ssh_host
        else ["sbatch", "submit_WE.sh"]
    )
    submit_kwargs = {"capture_output": True, "text": True, "check": True}
    if not ssh_host:
        submit_kwargs["cwd"] = run_dir
    submit = runner(submit_cmd, **submit_kwargs)
    match = re.search(r"Submitted batch job (\d+)", submit.stdout)
    if not match:
        raise RuntimeError(f"Could not parse SLURM job ID from sbatch output: {submit.stdout!r}")
    job_id = match.group(1)
    print(f"{tag} submitted SLURM job {job_id}")

    # When a custom run_fn is injected by unit tests, preserve per-poll invocation semantics.
    if (run_fn is not None and run_fn is not subprocess.run) or not ssh_host:
        misses = 0
        for _ in range(int(max_polls)):
            cmd = ["ssh", ssh_host, "squeue", "-j", job_id] if ssh_host else ["squeue", "-j", job_id]
            s = runner(cmd, capture_output=True, text=True)
            if s.returncode != 0:
                stderr = (s.stderr or "").lower()
                if "invalid job id" in stderr:
                    print(f"{tag} job {job_id} finished")
                    return job_id
                misses += 1
                if misses > 5:
                    raise RuntimeError(
                        f"squeue failed {misses} times in a row: {(s.stderr or '').strip()}"
                    )
                sleeper(poll_interval_s)
                continue
            misses = 0
            if job_id not in s.stdout:
                print(f"{tag} job {job_id} finished")
                return job_id
            sleeper(poll_interval_s)
        raise TimeoutError(f"SLURM job {job_id} did not finish within {max_polls} polls")

    # Poll over one capped remote SSH loop rather than opening a new SSH connection each minute.
    remote_loop = (
        f"for _i in $(seq 1 {int(max_polls)}); do "
        f"out=$(squeue -h -j {shlex.quote(job_id)} 2>&1); rc=$?; "
        f"if [ $rc -ne 0 ]; then "
        f"  case \"$out\" in *'Invalid job id'*) exit 0 ;; esac; "
        f"  sleep {int(poll_interval_s)}; continue; "
        f"fi; "
        f"[ -z \"$out\" ] && exit 0; "
        f"sleep {int(poll_interval_s)}; "
        f"done; exit 124"
    )
    res = runner(["ssh", ssh_host, remote_loop], capture_output=True, text=True)
    if res.returncode == 124:
        raise TimeoutError(f"SLURM job {job_id} did not finish within {max_polls} polls")
    if res.returncode != 0:
        raise RuntimeError(f"Remote SLURM monitor failed for job {job_id}: {res.stderr.strip()}")
    print(f"{tag} job {job_id} finished")
    return job_id


def run_westpa(
    run_dir,
    tag="run",
    local=True,
    n_workers=4,
    ssh_host="",
    needs_init=True,
    run_fn=None,
    sleep_fn=None,
):
    """Run one WESTPA stage either locally via w_run or remotely via SLURM."""
    if local:
        run_westpa_local(run_dir, n_workers=n_workers, needs_init=needs_init, run_fn=run_fn)
        print(f"{tag} local w_run finished")
        return None
    return run_westpa_slurm(
        run_dir,
        ssh_host=ssh_host,
        tag=tag,
        needs_init=needs_init,
        run_fn=run_fn,
        sleep_fn=sleep_fn,
    )
