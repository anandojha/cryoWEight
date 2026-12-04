#!/bin/bash

export WEST_SIM_ROOT="$PWD"
export SIM_NAME=$(basename "$WEST_SIM_ROOT")

export WM_WORK_MANAGER=processes
if [ -z "${WM_N_WORKERS:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NGPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    WM_N_WORKERS="${NGPUS:-1}"
    [ "$WM_N_WORKERS" -gt 0 ] 2>/dev/null || WM_N_WORKERS=1
  else
    WM_N_WORKERS=1
  fi
fi
export WM_N_WORKERS
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHON=$(which python)
