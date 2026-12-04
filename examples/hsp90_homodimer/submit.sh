#!/bin/bash
#SBATCH --job-name=hsp90_homodimer
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

if ! command -v conda >/dev/null 2>&1; then
  [ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc" 2>/dev/null || true
fi
if ! command -v conda >/dev/null 2>&1; then
  for _c in "${CONDA_BASE:-}" "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3" "$HOME/anaconda3"; do
    [ -f "$_c/etc/profile.d/conda.sh" ] && { source "$_c/etc/profile.d/conda.sh"; break; }
  done
fi
set -eo pipefail
command -v conda >/dev/null 2>&1 || { echo "conda not found. Load conda or set CONDA_BASE." >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CRYOWEIGHT_ENV:-cryoweight}"

BASE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$BASE"
N_WORKERS="${SLURM_GPUS_ON_NODE:-0}"
N_WORKERS="${N_WORKERS%%(*}"
N_WORKERS="${N_WORKERS##*:}"
[[ "$N_WORKERS" =~ ^[0-9]+$ ]] || N_WORKERS=0
export N_WORKERS
bash "$BASE/run.sh" "$@"
