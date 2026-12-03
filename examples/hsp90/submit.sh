#!/bin/bash
#SBATCH --job-name=cryoweight_hsp90
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=hsp90_%j.out

set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$SLURM_SUBMIT_DIR"

python "$REPO/cryoWEight.py" --system config.json --local --n-workers 8 init
python "$REPO/cryoWEight.py" --system config.json --local --n-workers 8 iterate --range 2 8 --eval-half2
